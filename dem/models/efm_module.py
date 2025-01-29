import time
from typing import Any, Dict, Optional

import hydra
import matplotlib.pyplot as plt
import numpy as np
import ot as pot
import torch
from torchmetrics import MeanMetric
from lightning import LightningModule
from hydra.utils import get_original_cwd
from lightning.pytorch.loggers import WandbLogger
from torchcfm.conditional_flow_matching import pad_t_like_x

from dem.utils.pylogger import RankedLogger
from dem.utils.data_utils import remove_mean
from dem.utils.logging_utils import fig_to_image
from dem.energies.base_energy_function import BaseEnergyFunction

from dem.models.components.scaling_wrapper import ScalingWrapper
from dem.models.components.noise_schedules import BaseNoiseSchedule
from dem.models.components.prioritised_replay_buffer import PrioritisedReplayBuffer
from dem.models.components.distribution_distances import compute_distribution_distances


log = RankedLogger(__name__, rank_zero_only=True)

EPSILON = 1e-6


@torch.no_grad()
def clip_targets(u: torch.Tensor, max_norm: float) -> torch.Tensor:
    norms = torch.linalg.vector_norm(u, dim=-1).detach()

    clip_coefficient = torch.clamp(max_norm / (norms + EPSILON), max=1)

    return u * clip_coefficient.unsqueeze(-1)


@torch.no_grad()
def odeint(x_0, u, n_steps=100):
    """Use Euler integration to integrate the time-varying vector field u from 0 to 1"""

    # x_0 is a tensor of shape (batch_size, 2) containing the initial positions
    # u is a time varying vector field (the trained neural network)
    # n_steps is the number of integration steps to run
    batch_size = x_0.shape[0]
    t = torch.linspace(0, 1, n_steps).to(x_0.device)
    dt = t[1] - t[0]
    x_t = torch.zeros(n_steps, *x_0.shape, dtype=x_0.dtype) # [T, B, D]
    x_t = x_t.to(x_0.device)
    x_t[0, :, :] = x_0

    for step_idx in range(n_steps-1):
        current_state = x_t[step_idx, :, :]
        current_time = t[step_idx].unsqueeze(0).repeat(batch_size, 1)
        x_t[step_idx + 1, :, :] = current_state + dt * u(current_time, current_state)
    return x_t


def mc_estimate_x1_2d(
    mu_1_given_t,
    sigma_1_given_t,
    num_mc_est,
    energy_fn,
):  
    sigma_1_given_t = sigma_1_given_t.unsqueeze(-1).repeat(1, num_mc_est, 1) # [B, num_mc_est, 1]
    mu_1_given_t = mu_1_given_t.unsqueeze(1).repeat(1, num_mc_est, 1) # [B, num_mc_est, D]
    x_1 = torch.randn_like(mu_1_given_t) * sigma_1_given_t + mu_1_given_t # [B, num_mc_est, D]
    boltz_weights = torch.vmap(energy_fn)(x_1.flatten(0, 1)) # [B * num_mc_est]
    boltz_weights = boltz_weights.view(*x_1.shape[:-1]) # [B, num_mc_est]
    boltz_weights = torch.softmax(boltz_weights, dim=1) # [B, num_mc_est]
    mc_x_1 = (x_1 * boltz_weights.unsqueeze(-1)).sum(dim=1) # [B, D]
    return mc_x_1


def mc_estimate_x1_3d(
    mu_1_given_t,      # [batch_size, num_atoms, 3]
    sigma_1_given_t,   # [batch_size, num_atoms, 3] or [batch_size, num_atoms, 1]
    num_mc_est,
    energy_fn,
):
    # Expand dimensions for MC samples
    # [B, num_atoms * spatial_dim] -> [B, num_mc_est, num_atoms * spatial_dim]
    sigma_1_given_t = sigma_1_given_t.unsqueeze(1).repeat(1, num_mc_est, 1)
    
    # [B, num_atoms * spatial_dim] -> [B, num_mc_est, num_atoms * spatial_dim]
    mu_1_given_t = mu_1_given_t.unsqueeze(1).repeat(1, num_mc_est, 1)
    
    # Generate MC samples: [B, num_mc_est, num_atoms * spatial_dim]
    x_1 = torch.randn_like(mu_1_given_t) * sigma_1_given_t + mu_1_given_t
    
    # Reshape for energy calculation: [B * num_mc_est, num_atoms * spatial_dim]
    x_1_flat = x_1.flatten(0, 1)
    
    # Calculate energy for each MC sample
    boltz_weights = energy_fn(x_1_flat)  # [B * num_mc_est]
    
    # Reshape weights back: [B, num_mc_est]
    boltz_weights = boltz_weights.view(x_1.shape[0], num_mc_est)
    
    # Convert to probabilities
    boltz_weights = torch.softmax(boltz_weights, dim=1)  # [B, num_mc_est]
    
    # Apply weights and sum over MC samples
    # [B, num_mc_est, num_atoms * spatial_dim] * [B, num_mc_est, 1]
    weighted_samples = x_1 * boltz_weights.unsqueeze(-1)
    
    # Sum over MC dimension to get final estimate: [B, num_atoms, 3]
    mc_x_1 = weighted_samples.sum(dim=1)
    
    return mc_x_1


def t_stratified_loss(batch_t, batch_loss, num_bins=5, loss_name=None):
    """Stratify loss by binning t."""
    flat_losses = batch_loss.flatten().detach().cpu().numpy()
    flat_t = batch_t.flatten().detach().cpu().numpy()
    
    bin_edges = np.linspace(0.0, 1.0 + 1e-3, num_bins + 1)
    bin_idx = np.sum(bin_edges[:, None] <= flat_t[None, :], axis=0) - 1
    
    t_binned_loss = np.bincount(bin_idx, weights=flat_losses)
    t_binned_n = np.bincount(bin_idx)
    stratified_losses = {}
    if loss_name is None:
        loss_name = "loss"
    for t_bin in np.unique(bin_idx).tolist():
        bin_start = bin_edges[t_bin]
        bin_end = bin_edges[t_bin + 1]
        t_range = f"{loss_name} t=[{bin_start:.2f},{bin_end:.2f})"
        range_loss = t_binned_loss[t_bin] / t_binned_n[t_bin]
        stratified_losses[t_range] = range_loss
    return stratified_losses


def get_wandb_logger(loggers):
    """Gets the wandb logger if it is the list of loggers otherwise returns None."""
    wandb_logger = None
    for logger in loggers:
        if isinstance(logger, WandbLogger):
            wandb_logger = logger
            break

    return wandb_logger


class OT_iEFM(object):
    def __init__(
        self,
        sigma_min,
        energy_fn,
        num_mc_estimates = 500,
        max_value = 1000.0,
        is_3d=False,
    ):
        self.sigma = sigma_min
        self.energy = energy_fn
        self.num_mc_est = num_mc_estimates
        self.max_value = max_value
        self.is_3d = is_3d

    def sample_noise_like(self, x):
        if self.is_3d:
            noise = torch.randn_like(x)
            return noise - noise.mean(dim=1, keepdim=True)
        else:
            return torch.randn_like(x)
    
    def compute_mu_t(self, x0, x1, t):
        # https://arxiv.org/abs/2408.16249: equation (9)
        return t * x1
    
    def compute_sigma_t(self, t):
        # https://arxiv.org/abs/2408.16249: equation (9)
        return 1 - (1 - self.sigma) * t
    
    def compute_mu_1_given_t(self, eps, x1, t):
        # https://arxiv.org/abs/2408.16249: equation (10)
        inv_t = torch.clamp_max(1 / t, self.max_value)
        sigma_t = self.compute_sigma_t(t)
        return x1 + (sigma_t * inv_t * eps)

    def compute_sigma_1_given_t(self, t):
        # https://arxiv.org/abs/2408.16249: equation (10)
        inv_t = torch.clamp_max(1 / t, self.max_value)
        return self.compute_sigma_t(t) * inv_t

    def sample_xt(self, x0, x1, t, eps):
        mu_t = self.compute_mu_t(x0, x1, t)
        sigma_t = self.compute_sigma_t(t)
        return mu_t + sigma_t * eps

    def conditional_vector_field(self, x0, mc_est_x1, xt, t):
        sigma_t = self.compute_sigma_t(t)
        x_t_minus_mu_t = mc_est_x1 - xt
        return x_t_minus_mu_t / sigma_t

    @torch.no_grad()
    def sample_location_and_conditional_flow(self, x0, x1, t=None):
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"
        
        t = pad_t_like_x(t, x0) + 1e-8
        eps = self.sample_noise_like(x0)
        xt = self.sample_xt(x0, x1, t, eps)
        
        mu_1_given_t = self.compute_mu_1_given_t(eps, x1, t)
        sigma_1_given_t = self.compute_sigma_1_given_t(t)
        if self.is_3d:
            mc_est_x1 = mc_estimate_x1_3d(
                mu_1_given_t=mu_1_given_t,
                sigma_1_given_t=sigma_1_given_t,
                num_mc_est=self.num_mc_est,
                energy_fn=self.energy,
            )
        else:
            mc_est_x1 = mc_estimate_x1_2d(
                mu_1_given_t=mu_1_given_t,
                sigma_1_given_t=sigma_1_given_t,
                num_mc_est=self.num_mc_est,
                energy_fn=self.energy,
            )
        ut = self.conditional_vector_field(x0, mc_est_x1, xt, t)
        return t, xt, ut


class EFMLitModule(LightningModule):
    
    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        energy_function: BaseEnergyFunction,
        buffer: PrioritisedReplayBuffer,
        num_init_samples: int,
        num_estimator_mc_samples: int,
        num_samples_to_generate_per_epoch: int,
        num_samples_to_sample_from_buffer: int,
        num_samples_to_save: int,
        eval_batch_size: int,
        num_integration_steps: int,
        sigma_min: float,
        noise_scale_max_value: float,
        compile: bool,
        input_scaling_factor: Optional[float] = None,
        output_scaling_factor: Optional[float] = None,
        target_clip_value: Optional[float] = None,
        partial_prior=None,
        init_from_prior=False,
        use_buffer=True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.net = net(energy_function=energy_function)
        if input_scaling_factor is not None or output_scaling_factor is not None:
            self.net = ScalingWrapper(self.net, input_scaling_factor, output_scaling_factor)
        self.target_clip_value = target_clip_value
        
        self.energy_function = energy_function
        self.buffer = buffer
        self.dim = self.energy_function.dimensionality
        if self.dim == 2:
            self.flow_matching = OT_iEFM(
                sigma_min=sigma_min,
                energy_fn=self.energy_function,
                num_mc_estimates=num_estimator_mc_samples,
                max_value=noise_scale_max_value,
                is_3d=False,
            )
        else:
            self.flow_matching = OT_iEFM(
                sigma_min=sigma_min,
                energy_fn=self.energy_function,
                num_mc_estimates=num_estimator_mc_samples,
                max_value=noise_scale_max_value,
                is_3d=True,
            )
        
        self.num_init_samples = num_init_samples
        self.num_samples_to_generate_per_epoch = num_samples_to_generate_per_epoch
        self.num_samples_to_sample_from_buffer = num_samples_to_sample_from_buffer
        self.num_samples_to_save = num_samples_to_save
        self.eval_batch_size = eval_batch_size
        self.num_integration_steps = num_integration_steps
        self.init_from_prior = init_from_prior
        self.partial_prior = partial_prior
        self.use_buffer = use_buffer
        self.compile = compile
        self.last_samples = None
        self.last_energies = None
        self.eval_step_outputs = []
        self.setup_metrics()
    
    def setup_metrics(self):
        self.efm_train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.val_nll_logdetjac = MeanMetric()
        self.test_nll_logdetjac = MeanMetric()
        self.val_nll_log_p_1 = MeanMetric()
        self.test_nll_log_p_1 = MeanMetric()
        self.val_nll = MeanMetric()
        self.test_nll = MeanMetric()
        self.val_nfe = MeanMetric()
        self.test_nfe = MeanMetric()
        self.val_energy_w2 = MeanMetric()
        self.val_dist_w2 = MeanMetric()
        self.val_dist_total_var = MeanMetric()

        self.val_efm_nll_logdetjac = MeanMetric()
        self.test_efm_nll_logdetjac = MeanMetric()
        self.val_efm_nll_log_p_1 = MeanMetric()
        self.test_efm_nll_log_p_1 = MeanMetric()
        self.val_efm_nll = MeanMetric()
        self.test_efm_nll = MeanMetric()
        self.val_efm_nfe = MeanMetric()
        self.test_efm_nfe = MeanMetric()
        self.val_efm_logz = MeanMetric()
        self.val_logz = MeanMetric()
        self.test_efm_logz = MeanMetric()
        self.test_logz = MeanMetric()

        self.val_buffer_nll_logdetjac = MeanMetric()
        self.val_buffer_nll_log_p_1 = MeanMetric()
        self.val_buffer_nll = MeanMetric()
        self.val_buffer_nfe = MeanMetric()
        self.val_buffer_logz = MeanMetric()
        self.test_buffer_nll_logdetjac = MeanMetric()
        self.test_buffer_nll_log_p_1 = MeanMetric()
        self.test_buffer_nll = MeanMetric()
        self.test_buffer_nfe = MeanMetric()
        self.test_buffer_logz = MeanMetric()

        self.val_train_nll_logdetjac = MeanMetric()
        self.val_train_nll_log_p_1 = MeanMetric()
        self.val_train_nll = MeanMetric()
        self.val_train_nfe = MeanMetric()
        self.val_train_logz = MeanMetric()
        self.test_train_nll_logdetjac = MeanMetric()
        self.test_train_nll_log_p_1 = MeanMetric()
        self.test_train_nll = MeanMetric()
        self.test_train_nfe = MeanMetric()
        self.test_train_logz = MeanMetric()

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the model `self.net`.

        :param x: A tensor of images.
        :return: A tensor of logits.
        """
        return self.net(t, x)
    
    def training_step(self, batch, batch_idx):
        loss = 0.0
        if self.use_buffer:
            iter_samples, _, _ = self.buffer.sample(self.num_samples_to_sample_from_buffer)
        else:
            iter_samples = self.prior.sample(self.num_samples_to_sample_from_buffer)
        
        times = torch.rand(
            (self.num_samples_to_sample_from_buffer,), device=iter_samples.device
        )
        source_samples = self.prior.sample(self.num_samples_to_sample_from_buffer)
        times, noised_samples, targets = self.flow_matching.sample_location_and_conditional_flow(
            source_samples, iter_samples, times
        )

        if self.target_clip_value is not None:
            targets = clip_targets(targets, self.target_clip_value)

        if self.energy_function.is_molecule:
            noised_samples = remove_mean(
                noised_samples,
                self.energy_function.n_particles,
                self.energy_function.n_spatial_dim,
            )
        
        predicted = self.forward(times, noised_samples)
        efm_loss  = ((predicted - targets) ** 2).mean(dim=-1)
        self.log_dict(
            t_stratified_loss(times, efm_loss, loss_name="train/stratified/efm_loss")
        )
        efm_loss = efm_loss.mean()
        loss = loss + efm_loss
        
        # update and log metrics
        self.efm_train_loss(efm_loss)
        self.log(
            "train/efm_loss",
            self.efm_train_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        optimizer.step(closure=optimizer_closure)
    
    def integrate(self, x_0, return_full_trajectory=False):
        trajectory = odeint(x_0, self, self.num_integration_steps)
        if return_full_trajectory:
            return trajectory
        return trajectory[-1]
    
    def generate_samples(self, num_samples: Optional[int] = None, return_full_trajectory: bool = False):
        num_samples = num_samples or self.num_samples_to_generate_per_epoch
        x_0 = self.prior.sample(num_samples).to(self.device)
        return self.integrate(x_0, return_full_trajectory=return_full_trajectory)

    def on_train_epoch_end(self) -> None:
        self.last_samples = self.generate_samples(return_full_trajectory=False)
        self.last_energies = self.energy_function(self.last_samples)

        self.buffer.add(self.last_samples, self.last_energies)

        self._log_energy_w2(prefix="val")
        if self.energy_function.is_molecule:
            self._log_dist_w2(prefix="val")
            self._log_dist_total_var(prefix="val")

    def _log_energy_w2(self, prefix="val"):
        if prefix == "test":
            data_set = self.energy_function.sample_val_set(self.eval_batch_size)
            generated_samples = self.generate_samples(
                num_samples=self.eval_batch_size,
            )
            generated_energies = self.energy_function(generated_samples)
        else:
            if len(self.buffer) < self.eval_batch_size:
                return
            data_set = self.energy_function.sample_test_set(self.eval_batch_size)
            _, generated_energies = self.buffer.get_last_n_inserted(self.eval_batch_size)

        energies = self.energy_function(self.energy_function.normalize(data_set))
        energy_w2 = pot.emd2_1d(energies.cpu().numpy(), generated_energies.cpu().numpy())

        self.log(
            f"{prefix}/energy_w2",
            self.val_energy_w2(energy_w2),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def _log_dist_w2(self, prefix="val"):
        if prefix == "test":
            data_set = self.energy_function.sample_val_set(self.eval_batch_size)
            generated_samples = self.generate_samples(
                num_samples=self.eval_batch_size
            )
        else:
            if len(self.buffer) < self.eval_batch_size:
                return
            data_set = self.energy_function.sample_test_set(self.eval_batch_size)
            generated_samples, _ = self.buffer.get_last_n_inserted(self.eval_batch_size)

        dist_w2 = pot.emd2_1d(
            self.energy_function.interatomic_dist(generated_samples).cpu().numpy().reshape(-1),
            self.energy_function.interatomic_dist(data_set).cpu().numpy().reshape(-1),
        )
        self.log(
            f"{prefix}/dist_w2",
            self.val_dist_w2(dist_w2),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def _log_dist_total_var(self, prefix="val"):
        if prefix == "test":
            data_set = self.energy_function.sample_val_set(self.eval_batch_size)
            generated_samples = self.generate_samples(
                num_samples=self.eval_batch_size
            )
        else:
            if len(self.buffer) < self.eval_batch_size:
                return
            data_set = self.energy_function.sample_test_set(self.eval_batch_size)
            generated_samples, _ = self.buffer.get_last_n_inserted(self.eval_batch_size)

        generated_samples_dists = (
            self.energy_function.interatomic_dist(generated_samples).cpu().numpy().reshape(-1),
        )
        data_set_dists = self.energy_function.interatomic_dist(data_set).cpu().numpy().reshape(-1)

        H_data_set, x_data_set = np.histogram(data_set_dists, bins=200)
        H_generated_samples, _ = np.histogram(generated_samples_dists, bins=(x_data_set))
        total_var = (
            0.5
            * np.abs(
                H_data_set / H_data_set.sum() - H_generated_samples / H_generated_samples.sum()
            ).sum()
        )

        self.log(
            f"{prefix}/dist_total_var",
            self.val_dist_total_var(total_var),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def eval_step(self, prefix: str, batch: torch.Tensor, batch_idx: int) -> None:
        if prefix == "test":
            batch = self.energy_function.sample_test_set(self.eval_batch_size)
        elif prefix == "val":
            batch = self.energy_function.sample_val_set(self.eval_batch_size)

        forward_samples = self.last_samples
        if forward_samples is None or self.eval_batch_size > len(forward_samples):
            forward_samples = self.generate_samples(num_samples=self.eval_batch_size, return_full_trajectory=False)
        
        # sample eval_batch_size from generated samples from efm to match dimensions
        # required for distribution metrics
        if len(forward_samples) != self.eval_batch_size:
            indices = torch.randperm(len(forward_samples))[: self.eval_batch_size]
            forward_samples = forward_samples[indices]

        if batch is None:
            # print("Warning batch is None skipping eval")
            log.log(
                30,
                "Warning batch is None skipping eval",
                rank=0,
            )
            self.eval_step_outputs.append({"gen_0": forward_samples})
            return
        
        times = torch.rand((self.eval_batch_size,), device=batch.device)
        source_samples = self.prior.sample(batch.shape[0])
        times, noised_samples, targets = self.flow_matching.sample_location_and_conditional_flow(
            source_samples, batch, times
        )
        if self.energy_function.is_molecule:
            noised_samples = remove_mean(
                noised_samples,
                self.energy_function.n_particles,
                self.energy_function.n_spatial_dim,
            )
        predicted = self.forward(times, noised_samples)
        if self.flow_matching.is_3d:
            efm_loss = ((predicted - targets) ** 2).mean(dim=(-1, -2))
        else:
            efm_loss = ((predicted - targets) ** 2).mean(dim=-1)
        
        # update and log metrics
        loss_metric = self.val_loss if prefix == "val" else self.test_loss
        loss_metric(efm_loss.mean())
        self.log(f"{prefix}/loss", loss_metric, on_step=True, on_epoch=True, prog_bar=True)
        to_log = {
            "data_0": batch,
            "gen_0": forward_samples,
        }
        self.eval_step_outputs.append(to_log)

    def validation_step(self, batch, batch_idx) -> None:
        self.eval_step("val", batch, batch_idx)
    
    def test_step(self, batch, batch_idx) -> None:
        self.eval_step("test", batch, batch_idx)
    
    def eval_epoch_end(self, prefix: str):
        wandb_logger = get_wandb_logger(self.loggers)
        # convert to dict of tensors assumes [batch, ...]
        outputs = {
            k: torch.cat([dic[k] for dic in self.eval_step_outputs], dim=0)
            for k in self.eval_step_outputs[0]
        }

        unprioritized_buffer_samples = None
        # Only plot efm samples
        self.energy_function.log_on_epoch_end(
            self.last_samples,
            self.last_energies,
            wandb_logger,
        )

        if "data_0" in outputs:
            # pad with time dimension 1
            names, dists = compute_distribution_distances(
                self.energy_function.unnormalize(outputs["gen_0"])[:, None],
                outputs["data_0"][:, None],
                self.energy_function,
            )
            names = [f"{prefix}/{name}" for name in names]
            d = dict(zip(names, dists))
            self.log_dict(d, sync_dist=True)

        self.eval_step_outputs.clear()

    def on_validation_epoch_end(self) -> None:
        self.eval_epoch_end("val")

    def on_test_epoch_end(self) -> None:
        wandb_logger = get_wandb_logger(self.loggers)
        self.eval_epoch_end("test")
        
        batch_size = 1000
        final_samples = []
        n_batches = self.num_samples_to_save // batch_size
        log.log(20, f"Generating {self.num_samples_to_save} samples for final evaluation", rank=0)
        for i in range(n_batches):
            start = time.time()
            samples = self.generate_samples(num_samples=batch_size, return_full_trajectory=False)
            final_samples.append(samples)
            end = time.time()
            log.log(20, f"Generated {batch_size} samples in {end - start:.2f} seconds", rank=0)

            if i == 0:
                self.energy_function.log_on_epoch_end(
                    samples,
                    self.energy_function(samples),
                    wandb_logger,
                )

        final_samples = torch.cat(final_samples, dim=0)
        output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
        
        path = f"{output_dir}/samples_{self.num_samples_to_save}.pt"
        torch.save(final_samples, path)
        print(f"Saving samples to {path}")
        import os

        wandb_run_id = wandb_logger.experiment.id
        samples_dir = f"{self.energy_function.name}_{wandb_run_id}"
        os.makedirs(samples_dir, exist_ok=True)
        path2 = f"{samples_dir}/samples_{self.num_samples_to_save}.pt"
        torch.save(final_samples, path2)
        print(f"Saving samples to {path2}")

    def setup(self, stage: str) -> None:
        # send model to appropriate device
        self.to(self.device)
        self.prior = self.partial_prior(device=self.device)
        if self.init_from_prior:
            init_states = self.prior.sample(self.num_init_samples)
        else:
            x0 = self.prior.sample(self.num_init_samples).to(self.device)
            init_states = self.integrate(x0, return_full_trajectory=False)
        
        init_energies = self.energy_function(init_states)
        self.buffer.add(init_states, init_energies)
        
        if self.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": self.hparams.lr_scheduler_update_frequency,
                },
            }
        return {"optimizer": optimizer}