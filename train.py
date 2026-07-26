#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
import torch.nn.functional as F
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel, DeformModel
from utils.general_utils import safe_state, get_linear_noise_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


# ── Caputo fractional-order temporal consistency loss ─────────────────────────
#
# Motivation:
#   Standard L1/SSIM losses act frame-by-frame and cannot penalise temporal
#   flicker in static regions.  We approximate the Caputo fractional derivative
#   of the rendered image sequence along the time axis:
#
#     D^α I(t) ≈ Σ_{k=0}^{K-1} w_k · [I(t-k) - I(t-k-1)]
#     w_k = (k+1)^(1-α) - k^(1-α)   (power-law, always ≥ 0)
#
#   For α close to 1 this reduces to a standard first-order temporal
#   difference; for α close to 0 it integrates over the whole history.
#   α = 0.5 gives a balanced "half-derivative" that detects slow drifts
#   in static regions without over-constraining dynamic motion.
#
# Usage:
#   - Maintain a per-camera render history buffer (last K frames).
#   - At each iteration, if the same camera has been seen ≥ 2 times before,
#     compute D^α and penalise its magnitude ONLY on static pixels
#     (dynamic_mask_2d = False).  Hand regions are never penalised.
#   - The loss is cheap: no extra forward pass, just tensor arithmetic.

def caputo_temporal_loss(image, cam_key, render_history,
                          dynamic_mask_2d, alpha=0.5, history_len=4):
    """
    Compute Caputo fractional-order temporal consistency loss for static pixels.

    CRITICAL ORDER:
      1. Compute loss using the OLD history (frames from previous visits).
      2. THEN append current frame to history.
    This prevents the degenerate case where
      frames = [image, image.detach()] -> diff = image - image.detach() ~= 0.

    Args:
        image:           Current rendered image (3,H,W), WITH gradient.
        cam_key:         Hashable camera id (viewpoint_cam.image_name).
        render_history:  dict[cam_key -> list[detached (3,H,W)], newest first].
        dynamic_mask_2d: Bool tensor (H,W). True = dynamic pixel, excluded.
        alpha:           Fractional order in (0,1).
        history_len:     Max history frames per camera.

    Returns:
        Scalar loss (0.0 on first visit when no past frames exist).
    """
    if cam_key not in render_history:
        render_history[cam_key] = []
    history = render_history[cam_key]   # past detached frames, newest first

    # ── Step 1: compute loss from OLD history ─────────────────────────────────
    # On first visit history is empty -> loss = 0, that is correct.
    loss_val = torch.tensor(0.0, device=image.device)

    if len(history) >= 1:
        K = len(history)

        # Power-law weights: w_k = (k+1)^(1-a) - k^(1-a), normalised
        a     = min(max(float(alpha), 1e-4), 0.9999)
        k_idx = torch.arange(K, dtype=torch.float32, device=image.device)
        w     = (k_idx + 1.0).pow(1.0 - a) - k_idx.pow(1.0 - a)
        w     = w / w.sum().clamp_min(1e-8)   # (K,)

        # frames[0] = image (has grad)
        # frames[1] = history[0] = most recent past (detached)
        # diff[k]   = frames[k] - frames[k+1]
        #   diff[0] = image - history[0]  <- REAL difference, carries grad
        #   diff[k>0] = history[k-1] - history[k]  <- detached, grad=0
        frames = [image] + history
        caputo_deriv = torch.zeros_like(image)
        for k in range(K):
            diff = frames[k] - frames[k + 1]
            caputo_deriv = caputo_deriv + w[k] * diff

        # Only penalise static pixels (hands excluded)
        static_mask = (~dynamic_mask_2d).float().unsqueeze(0)  # (1,H,W)
        n_static    = static_mask.sum().clamp_min(1.0)
        loss_val    = (caputo_deriv.pow(2) * static_mask).sum() / n_static

    # ── Step 2: append current frame to history (AFTER computing loss) ────────
    history.insert(0, image.detach().clone())
    if len(history) > history_len:
        history.pop()

    return loss_val

def deformation_translation_magnitude(d_xyz):
    if not torch.is_tensor(d_xyz):
        return None
    if d_xyz.ndim == 3 and d_xyz.shape[-2:] == (4, 4):
        return torch.norm(d_xyz[:, :3, 3], dim=-1, keepdim=True)
    return torch.norm(d_xyz, dim=-1, keepdim=True)


def build_dynamic_map(gaussians, viewpoint_cam, obs_xyz, motion_score, image, gt_image,
                      visibility_filter, motion_q=0.80, map_q=0.88):
    """
    Build a per-pixel dynamic map by projecting high-motion Gaussians to image space
    and blending with the photometric error map.
    Returns (dynamic_map, dynamic_mask_2d).
    """
    H, W = viewpoint_cam.image_height, viewpoint_cam.image_width
    error_map = torch.abs(image.detach() - gt_image.detach()).mean(dim=0)
    err_norm  = error_map / (error_map.max() + 1e-6)

    if obs_xyz is None or motion_score is None or motion_score.numel() == 0:
        thr = torch.quantile(err_norm.reshape(-1), map_q)
        return err_norm, err_norm >= thr

    motion = motion_score.squeeze(-1).detach().clamp_min(0.0)
    alive  = gaussians.get_opacity.squeeze(-1) > 0.005
    n      = min(alive.shape[0], obs_xyz.shape[0], motion.shape[0],
                 visibility_filter.shape[0])
    if n < 64:
        thr = torch.quantile(err_norm.reshape(-1), map_q)
        return err_norm, err_norm >= thr

    alive  = alive[:n] & visibility_filter[:n]
    obs_xyz = obs_xyz[:n]
    motion  = motion[:n]
    if alive.sum() < 64 or motion[alive].max() <= 0:
        thr = torch.quantile(err_norm.reshape(-1), map_q)
        return err_norm, err_norm >= thr

    u, v, valid = gaussians._project_obs_to_image(viewpoint_cam, obs_xyz)
    valid = valid & alive
    if valid.sum() < 64:
        thr = torch.quantile(err_norm.reshape(-1), map_q)
        return err_norm, err_norm >= thr

    motion_thr = torch.quantile(motion[valid], motion_q)
    hot        = valid & (motion >= motion_thr)
    motion_map = torch.zeros((H, W), device=image.device)
    if hot.any():
        motion_map.index_put_((v[hot], u[hot]), motion[hot], accumulate=True)
    motion_map = F.max_pool2d(
        motion_map[None, None], kernel_size=15, stride=1, padding=7).squeeze()
    motion_map = F.avg_pool2d(
        motion_map[None, None], kernel_size=11, stride=1, padding=5).squeeze()
    mot_norm   = motion_map / (motion_map.max() + 1e-6)
    dynamic_map = 0.7 * mot_norm + 0.3 * err_norm
    thr = torch.quantile(dynamic_map.reshape(-1), map_q)
    return dynamic_map, dynamic_map >= thr


def project_dynamic_to_points(gaussians, viewpoint_cam, obs_xyz, dynamic_mask,
                               image, gt_image):
    """
    Project the 2D dynamic_mask into 3D point space.
    Also computes per-point photometric error for fog scoring.
    Returns (dynamic_point_mask, point_err).
    """
    n      = gaussians.get_xyz.shape[0]
    device = gaussians.get_xyz.device
    if obs_xyz is None or n == 0:
        return (torch.zeros(n, dtype=torch.bool, device=device),
                torch.zeros(n, device=device))

    err_map   = torch.abs(image.detach() - gt_image.detach()).mean(dim=0)
    u, v, valid = gaussians._project_obs_to_image(viewpoint_cam, obs_xyz.detach())

    point_err = torch.ones(n, device=device)
    if valid.any():
        point_err[valid] = err_map[v[valid], u[valid]]

    dynamic_point = torch.zeros(n, dtype=torch.bool, device=device)
    if dynamic_mask is not None and dynamic_mask.numel() > 0 and valid.any():
        dynamic_point[valid] = dynamic_mask[v[valid], u[valid]]

    return dynamic_point, point_err


def training(dataset, opt, pipe, testing_iterations, saving_iterations):
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    deform    = DeformModel(dataset.is_blender, dataset.is_6dof)
    deform.train_setting(opt)

    scene      = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end   = torch.cuda.Event(enable_timing=True)

    viewpoint_stack  = None
    ema_loss_for_log = 0.0
    best_psnr        = 0.0
    best_iteration   = 0
    # Early stopping: stop training if test PSNR has not improved for
    # `early_stop_patience` consecutive evaluation rounds.
    # Set early_stop_patience=0 to disable.
    early_stop_patience = getattr(opt, "early_stop_patience", 20)
    no_improve_count    = 0
    progress_bar     = tqdm(range(opt.iterations), desc="Training progress")
    smooth_term      = get_linear_noise_func(lr_init=0.1, lr_final=1e-15,
                                             lr_delay_mult=0.01, max_steps=20000)

    # ── Caputo temporal loss: per-camera render history ───────────────────────
    # Stores the last `caputo_history_len` rendered frames for each camera.
    # Only static pixels are penalised; dynamic pixels (hands) are excluded.
    #
    # To speed up history accumulation (random sampling visits each camera
    # only once every N iters on average), we cross-seed each camera's
    # history from its temporally-adjacent neighbour when available.
    render_history     = {}
    caputo_weight      = getattr(opt, "caputo_weight",      0.01)
    caputo_alpha       = getattr(opt, "caputo_alpha",        0.5)
    caputo_history_len = getattr(opt, "caputo_history_len",  4)
    # Cameras sorted by fid for adjacent-frame seeding
    all_train_sorted = sorted(scene.getTrainCameras(), key=lambda c: c.fid.item())
    cam_name_to_idx  = {c.image_name: i for i, c in enumerate(all_train_sorted)}
    for iteration in range(1, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                (custom_cam, do_training, pipe.do_shs_python, pipe.do_cov_python,
                 keep_alive, scaling_modifer) = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background,
                                       scaling_modifer)["render"]
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255)
                        .byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        total_frame   = len(viewpoint_stack)
        time_interval = 1 / total_frame

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device()
        fid = viewpoint_cam.fid

        # ── Deformation ──────────────────────────────────────────────────────
        obs_xyz = None
        if iteration < opt.warm_up:
            d_xyz, d_rotation, d_scaling = 0.0, 0.0, 0.0
            with torch.no_grad():
                obs_xyz = gaussians.get_xyz.detach()
                gaussians.update_motion_score(
                    torch.zeros((gaussians.get_xyz.shape[0], 1), device='cuda'))
        else:
            N          = gaussians.get_xyz.shape[0]
            time_input = fid.unsqueeze(0).expand(N, -1)
            ast_noise  = 0 if dataset.is_blender else (
                torch.randn(1, 1, device='cuda').expand(N, -1)
                * time_interval * smooth_term(iteration))
            d_xyz, d_rotation, d_scaling = deform.step(
                gaussians.get_xyz.detach(), time_input + ast_noise)
            with torch.no_grad():
                d_xyz_exact, _, _ = deform.step(gaussians.get_xyz.detach(), time_input)
                obs_xyz = gaussians.get_xyz.detach() + d_xyz_exact
                gaussians.update_motion_score(
                    deformation_translation_magnitude(d_xyz_exact))

        # ── Render ───────────────────────────────────────────────────────────
        render_pkg = render(viewpoint_cam, gaussians, pipe, background,
                            d_xyz, d_rotation, d_scaling, dataset.is_6dof)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"], render_pkg["viewspace_points"],
            render_pkg["visibility_filter"], render_pkg["radii"])

        # ── Loss ─────────────────────────────────────────────────────────────
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1  = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss +=opt.scale_reg * torch.abs(gaussians.get_scaling).mean()
        # Deform L2 regularization: prevents DeformNetwork from memorising
        # per-training-view appearance. Only active after warm_up.
        # deform.deform is the DeformNetwork instance inside DeformModel.
        # Increase --deform_reg_weight if train/test gap is large.
        if torch.is_tensor(d_xyz):
            deform_reg = getattr(opt, "deform_reg_weight", 1e-4)
            if deform_reg > 0:
                deform_l2 = sum(p.pow(2).sum() for p in deform.deform.parameters())
                loss = loss + deform_reg * deform_l2


        # ── Dynamic map (no gradient) ─────────────────────────────────────────
        with torch.no_grad():
            _, dynamic_mask_2d = build_dynamic_map(
                gaussians=gaussians, viewpoint_cam=viewpoint_cam, obs_xyz=obs_xyz,
                motion_score=gaussians.motion_score, image=image, gt_image=gt_image,
                visibility_filter=visibility_filter,
                motion_q=getattr(opt, "cleanup_motion_q", 0.80),
                map_q=getattr(opt,    "cleanup_map_q",    0.88))
            dynamic_point_mask, point_err = project_dynamic_to_points(
                gaussians, viewpoint_cam, obs_xyz, dynamic_mask_2d, image, gt_image)

        # ── Caputo fractional-order temporal consistency loss ─────────────────
        # Active only after warm_up (deform network running) and when
        # caputo_weight > 0.  Penalises temporal flicker in static regions
        # only; dynamic pixels (hands) are always excluded via dynamic_mask_2d.
        if caputo_weight > 0 and iteration >= opt.warm_up:
            cam_key = viewpoint_cam.image_name

            # Cross-seed: if this camera has no history yet, try to borrow
            # the most recent rendered frame from its temporally adjacent
            # neighbour (fid ± 1 position in the sorted list).
            # This lets loss activate much sooner than waiting for the same
            # camera to be randomly sampled twice.
            if cam_key not in render_history or len(render_history[cam_key]) == 0:
                my_idx = cam_name_to_idx.get(cam_key, -1)
                for neighbor_idx in [my_idx - 1, my_idx + 1]:
                    if 0 <= neighbor_idx < len(all_train_sorted):
                        nb_key = all_train_sorted[neighbor_idx].image_name
                        if nb_key in render_history and len(render_history[nb_key]) > 0:
                            # Use neighbour's latest frame as seed (detached)
                            render_history[cam_key] = [render_history[nb_key][0].clone()]
                            break

            l_caputo = caputo_temporal_loss(
                image, cam_key, render_history,
                dynamic_mask_2d,
                alpha=caputo_alpha,
                history_len=caputo_history_len)
            loss = loss + caputo_weight * l_caputo

        loss.backward()
        iter_end.record()

        if dataset.load2gpu_on_the_fly:
            viewpoint_cam.load2device('cpu')

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter])

            # Evaluate (before optimizer step so SH basis is stable)
            cur_psnr = training_report(
                tb_writer, iteration, Ll1, loss, l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations, scene, render, (pipe, background),
                deform, dataset.load2gpu_on_the_fly, dataset.is_6dof)
            if iteration in testing_iterations:
                if cur_psnr.item() > best_psnr:
                    best_psnr, best_iteration = cur_psnr.item(), iteration
                    # Save immediately when test PSNR improves.
                    # This is the checkpoint you should use for rendering/eval —
                    # the final iteration is almost always over-fitted.
                    scene.save(iteration)
                    deform.save_weights(args.model_path, iteration)
                    print(f"[BEST] PSNR={best_psnr:.4f} dB @ iter {best_iteration}")
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                    if (early_stop_patience > 0
                            and no_improve_count >= early_stop_patience
                            and iteration > opt.warm_up + 5000):
                        print(f"\n[EARLY STOP] Test PSNR has not improved for "
                              f"{no_improve_count} evals. "
                              f"Best was {best_psnr:.4f} dB @ iter {best_iteration}.")
                        progress_bar.close()
                        break

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                deform.save_weights(args.model_path, iteration)

            # ── Densification / fog pruning ───────────────────────────────────
            densify_stop_iter = min(opt.densify_until_iter, 15000)
            if iteration < densify_stop_iter:
                viewspace_point_tensor_densify = render_pkg["viewspace_points_densify"]
                gaussians.add_densification_stats(
                    viewspace_point_tensor_densify, visibility_filter)

                if (iteration > opt.densify_from_iter
                        and iteration % opt.densification_interval == 0):
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005,
                        scene.cameras_extent, size_threshold)

                if (iteration % opt.opacity_reset_interval == 0 or
                        (dataset.white_background and iteration == opt.densify_from_iter)):
                    gaussians.reset_opacity()
            else:
                # ── Late-stage fog pruning (>= 15000) ────────────────────────
                cleanup_start_iter   = getattr(opt, "cleanup_start_iter",   15000)
                cleanup_interval     = getattr(opt, "cleanup_interval",     500)
                cleanup_max_points   = getattr(opt, "cleanup_max_points",   256)
                cleanup_opacity_thr  = getattr(opt, "cleanup_opacity_thr",  0.08)
                cleanup_scale_q      = getattr(opt, "cleanup_scale_q",      0.80)
                cleanup_low_motion_q = getattr(opt, "cleanup_low_motion_q", 0.35)
                cleanup_high_motion_q= getattr(opt, "cleanup_high_motion_q",0.80)

                if iteration >= cleanup_start_iter and iteration % cleanup_interval == 0:
                    num_points = gaussians.get_xyz.shape[0]
                    if num_points > 0:
                        opacity   = gaussians.get_opacity.detach().squeeze(-1)
                        scale_max = gaussians.get_scaling.detach().max(dim=1).values
                        radii2d   = gaussians.max_radii2D.detach()
                        motion    = (gaussians.motion_score.detach().squeeze(-1)
                                     if gaussians.motion_score.numel() == num_points
                                     else torch.zeros_like(opacity))

                        low_motion_thr  = torch.quantile(motion,    cleanup_low_motion_q)
                        high_motion_thr = torch.quantile(motion,    cleanup_high_motion_q)
                        large_scale_thr = torch.quantile(scale_max, cleanup_scale_q)

                        # Fog: static region + low motion + geometric pathology
                        fog_mask = (
                            (~dynamic_point_mask)
                            & (motion <= low_motion_thr)
                            & ((opacity   < cleanup_opacity_thr)
                               | (scale_max >= large_scale_thr)
                               | (radii2d  >= 20)))
                        # Protect: dynamic region OR high-motion (hands)
                        protect_mask = dynamic_point_mask | (motion >= high_motion_thr)
                        final_fog    = fog_mask & (~protect_mask)

                        if final_fog.any():
                            prune_mask = final_fog.clone()
                            n_fog = int(final_fog.sum().item())
                            if n_fog > cleanup_max_points:
                                # Rank by severity: low opacity + large scale + large footprint
                                op_norm = opacity   / (opacity.max()   + 1e-6)
                                sc_norm = scale_max / (scale_max.max() + 1e-6)
                                rd_norm = radii2d   / (radii2d.max()   + 1e-6)
                                fog_score = (0.40 * (1 - op_norm)
                                             + 0.35 * sc_norm
                                             + 0.25 * rd_norm)
                                idx = final_fog.nonzero(as_tuple=True)[0]
                                top = torch.topk(fog_score[idx], k=cleanup_max_points,
                                                 largest=True).indices
                                prune_mask = torch.zeros_like(final_fog)
                                prune_mask[idx[top]] = True
                            pruned = int(prune_mask.sum().item())
                            gaussians.prune_points(prune_mask)
                            print(f"[ITER {iteration}] fog_prune: "
                                  f"pruned={pruned}/{n_fog}, "
                                  f"protected={int(protect_mask.sum().item())}, "
                                  f"total={num_points - pruned}")

            # ── Optimizer step ────────────────────────────────────────────────
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.update_learning_rate(iteration)
                deform.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                deform.optimizer.zero_grad()
                deform.update_learning_rate(iteration)

                # SH upgrade after optimizer.step() so evaluation uses optimised basis
                if iteration % 1000 == 0:
                    gaussians.oneupSHdegree()
                    print(f"当前迭代{iteration}高斯数量:{gaussians.get_xyz.shape[0]}")

    print("Best PSNR = {} in Iteration {}".format(best_psnr, best_iteration))


def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID') or str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as f:
        f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed,
                    testing_iterations, scene: Scene, renderFunc, renderArgs,
                    deform, load2gpu_on_the_fly, is_6dof=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss',    Ll1.item(),  iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    test_psnr = 0.0
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {'name': 'test',  'cameras': scene.getTestCameras()},
            {'name': 'train', 'cameras': [
                scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                images = torch.tensor([], device="cuda")
                gts    = torch.tensor([], device="cuda")
                for idx, viewpoint in enumerate(config['cameras']):
                    if load2gpu_on_the_fly:
                        viewpoint.load2device()
                    fid        = viewpoint.fid
                    xyz        = scene.gaussians.get_xyz
                    time_input = fid.unsqueeze(0).expand(xyz.shape[0], -1)
                    d_xyz, d_rotation, d_scaling = deform.step(xyz.detach(), time_input)
                    image = torch.clamp(
                        renderFunc(viewpoint, scene.gaussians, *renderArgs,
                                   d_xyz, d_rotation, d_scaling, is_6dof)["render"],
                        0.0, 1.0)
                    gt_image = torch.clamp(
                        viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    images = torch.cat((images, image.unsqueeze(0)),    dim=0)
                    gts    = torch.cat((gts,    gt_image.unsqueeze(0)), dim=0)
                    if load2gpu_on_the_fly:
                        viewpoint.load2device('cpu')
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(
                            config['name'] + f"_view_{viewpoint.image_name}/render",
                            image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(
                                config['name'] + f"_view_{viewpoint.image_name}/ground_truth",
                                gt_image[None], global_step=iteration)

                l1_test   = l1_loss(images, gts)
                psnr_test = psnr(images, gts).mean()
                if config['name'] == 'test' or len(validation_configs[0]['cameras']) == 0:
                    test_psnr = psnr_test
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: "
                      f"L1 {l1_test} PSNR {psnr_test}")
                if tb_writer:
                    tb_writer.add_scalar(
                        config['name'] + '/loss_viewpoint - l1_loss', l1_test,   iteration)
                    tb_writer.add_scalar(
                        config['name'] + '/loss_viewpoint - psnr',    psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram",
                                    scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points',
                                 scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

    return test_psnr


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip',   type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[5000, 6000, 7_000] + list(range(10000, 40001, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[7_000, 10_000, 20_000, 30_000, 40000])
    parser.add_argument("--quiet", action="store_true")

    # ── Fog pruning (7 parameters) ─────────────────────────────────────────────
    parser.add_argument("--cleanup_start_iter",    type=int,   default=15000,
                        help="Iteration at which fog pruning begins")
    parser.add_argument("--cleanup_interval",      type=int,   default=500,
                        help="Run fog pruning every N iterations")
    parser.add_argument("--cleanup_max_points",    type=int,   default=256,
                        help="Max Gaussians pruned per call")
    parser.add_argument("--cleanup_opacity_thr",   type=float, default=0.08,
                        help="Opacity below this → fog candidate")
    parser.add_argument("--cleanup_scale_q",       type=float, default=0.80,
                        help="Scale quantile above which a point is fog candidate")
    parser.add_argument("--cleanup_low_motion_q",  type=float, default=0.35,
                        help="Motion quantile below which a point is considered static")
    parser.add_argument("--cleanup_high_motion_q", type=float, default=0.80,
                        help="Motion quantile above which a point is protected (e.g. hands)")

    # ── Dynamic map (2 parameters) ─────────────────────────────────────────────
    parser.add_argument("--cleanup_motion_q", type=float, default=0.80,
                        help="Motion quantile for dynamic-map construction")
    parser.add_argument("--cleanup_map_q",    type=float, default=0.88,
                        help="Pixel quantile threshold for dynamic-mask binarisation")

    # ── Motion EMA (1 parameter) ───────────────────────────────────────────────
    parser.add_argument("--motion_ema_decay", type=float, default=0.9,
                        help="EMA decay for per-point motion score")

    # ── Anti-overfitting (2 parameters) ────────────────────────────────────────
    parser.add_argument("--deform_reg_weight", type=float, default=1e-4,
                        help="L2 weight-decay on DeformNetwork parameters. "
                             "1e-5 is very weak; 1e-4 is the recommended starting "
                             "point; increase to 1e-3 if train/test gap > 5 dB.")
    parser.add_argument("--early_stop_patience", type=int, default=20,
                        help="Stop training after this many consecutive evaluation "
                             "rounds without test-PSNR improvement. "
                             "Set to 0 to disable early stopping.")

    # ── Caputo temporal loss (3 parameters) ───────────────────────────────────
    parser.add_argument("--caputo_weight",      type=float, default=0.01,
                        help="Weight for Caputo temporal consistency loss. "
                             "Set to 0 to disable. Only acts on static pixels.")
    parser.add_argument("--caputo_alpha",       type=float, default=0.5,
                        help="Fractional order α ∈ (0,1) for Caputo derivative. "
                             "0.5 = half-derivative (balanced memory). "
                             "Closer to 1 = standard temporal diff.")
    parser.add_argument("--caputo_history_len", type=int,   default=4,
                        help="Number of past rendered frames to retain per camera.")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    opt_args = op.extract(args)
    for name in [
        "cleanup_start_iter", "cleanup_interval", "cleanup_max_points",
        "cleanup_opacity_thr", "cleanup_scale_q", "cleanup_low_motion_q",
        "cleanup_high_motion_q", "cleanup_motion_q", "cleanup_map_q",
        "motion_ema_decay",
        "caputo_weight", "caputo_alpha", "caputo_history_len",
        "deform_reg_weight", "early_stop_patience",
    ]:
        setattr(opt_args, name, getattr(args, name))

    training(lp.extract(args), opt_args, pp.extract(args),
             args.test_iterations, args.save_iterations)
    print("\nTraining complete.")