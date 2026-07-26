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
import cv2
import kornia
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torch.nn as nn
from torch.autograd import Variable
from math import exp
from scipy.special import gamma
from scipy.ndimage import gaussian_filter
from scipy.fftpack import fft2, ifft2, fftshift, ifftshift
import torchvision.models.optical_flow as optical_flow




def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def kl_divergence(rho, rho_hat):
    rho_hat = torch.mean(torch.sigmoid(rho_hat), 0)
    rho = torch.tensor([rho] * len(rho_hat)).cuda()
    return torch.mean(
        rho * torch.log(rho / (rho_hat + 1e-5)) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat + 1e-5)))


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


# 娣诲姞娣卞害鎹熷け鍑芥暟
def depth_loss(pred_depth, gt_depth, mask=None):
    """
    璁＄畻娣卞害鍥句箣闂寸殑鎹熷け

    Args:
        pred_depth: 棰勬祴娣卞害鍥撅紝褰㈢姸涓?[B, H, W] 鎴?[H, W]
        gt_depth: 鐪熷疄娣卞害鍥撅紝褰㈢姸涓?[B, H, W] 鎴?[H, W]
        mask: 鏈夋晥鍖哄煙鎺╃爜锛屽舰鐘朵笌娣卞害鍥剧浉鍚?
    Returns:
        娣卞害鎹熷け鍊?    """
    # 纭繚杈撳叆鑷冲皯鏄?缁寸殑 [B, H, W]
    if len(pred_depth.shape) == 2:
        pred_depth = pred_depth.unsqueeze(0)
    if len(gt_depth.shape) == 2:
        gt_depth = gt_depth.unsqueeze(0)
    if mask is not None and len(mask.shape) == 2:
        mask = mask.unsqueeze(0)

    # 纭繚鎺╃爜鏄竷灏旂被鍨?    if mask is not None and not mask.dtype == torch.bool:
        mask = mask > 0.5

    # 濡傛灉娌℃湁鎺╃爜锛屽垯浣跨敤鍏?鎺╃爜
    if mask is None:
        mask = torch.ones_like(pred_depth, dtype=torch.bool)

    # Ensure mask and depth tensors share the same shape.
    assert pred_depth.shape == mask.shape, f"pred_depth shape {pred_depth.shape} != mask shape {mask.shape}"
    assert gt_depth.shape == mask.shape, f"gt_depth shape {gt_depth.shape} != mask shape {mask.shape}"

    # Apply mask and compute L1 depth loss.
    pred_masked = pred_depth[mask]
    gt_masked = gt_depth[mask]

    if pred_masked.numel() == 0:
        return torch.tensor(0.0, device=pred_depth.device, requires_grad=True)

    return torch.abs(pred_masked - gt_masked).mean()

def _edge_loss(pred,target):
    if len(pred.shape) == 3:
        pred = pred.unsqueeze(0)
    if pred.shape[1] ==1:
        pred = pred.repeat(1,3,1,1)
    if len(target.shape) == 3:
        target = target.unsqueeze(0)
    if target.shape[1] ==1:
        target = target.repeat(1,3,1,1)
    pred_edge = kornia.filters.sobel(pred)
    target_edge = kornia.filters.sobel(target)
    edge_loss=torch.mean(torch.abs(pred_edge - target_edge))
    weights = torch.tensor([0.2989, 0.5870, 0.1140]).to(pred.device)  # 鍩轰簬浜虹溂鎰熺煡鐨勬潈閲?    weighted_loss = torch.mean(edge_loss * weights)
    return weighted_loss

#鍒嗘暟闃惰竟缂樻娴嬪櫒
def preprocess_image(gt):
    # Check if input is a NumPy array
    if isinstance(gt, torch.Tensor):
        gt = gt.cpu().numpy()  # Convert Tensor to NumPy
        gt = gt.squeeze()  # Squeeze to remove extra dimensions
    elif isinstance(gt, Image.Image):
        gt = np.array(gt)  # Convert PIL Image to NumPy

    # Ensure the image is a valid NumPy array
    if not isinstance(gt, np.ndarray):
        raise ValueError("Input must be a NumPy array, Tensor, or PIL Image.")

    # Convert image to single channel if needed
    if len(gt.shape) == 3 and gt.shape[2] == 3:  # If RGB, convert to grayscale
        gt = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    elif len(gt.shape) > 2:
        raise ValueError("Input image must be single or three channels.")

    return gt
# FrFT (Fractional Fourier Transform)
def frft(signal, alpha):
    N = signal.shape[0]
    x = np.arange(N)
    fx = np.exp(-1j * np.pi * alpha * (x ** 2) / N)
    signal = signal * fx
    signal = fftshift(fft2(ifftshift(signal)))  # Perform FFT with centering
    signal = signal * fx
    return signal


# Inverse FrFT
def ifrft(signal, alpha):
    return frft(signal, -alpha)


# Compute Mask Coefficients m_n
def calculate_mask_coefficients(theta, beta, n_terms):
    """
    Calculate the mask coefficients m_n based on the given formula.

    Args:
    - theta (float): Order of the derivative operator.
    - beta (float): Input variable (commonly related to pixel positions or frequency values).
    - n_terms (int): Number of terms to compute in the mask.

    Returns:
    - mask_coefficients (list): List of m_n coefficients.
    """
    mask_coefficients = []

    for n in range(-1, n_terms):
        if n == -1:
            # m_{-1} term
            m_n = (2 * gamma(theta + 1) / gamma(theta / 2 + 1)) * ((beta ** 2 / 8) + theta / 4)
        elif n == 0:
            # m_0 term
            term1 = -2 * gamma(theta + 1) / gamma(theta / 2 + 1) * (1 - (beta ** 2 / 4))
            term2 = (-2 * gamma(theta + 1) / gamma(theta / 2 + 2)) * ((beta ** 2 / 8) + theta / 4)
            m_n = term1 + term2
        else:
            # m_n term for n >= 1
            term1 = (
                            (2 * (-1) ** (n - 1) * gamma(theta + 1)) /
                            (gamma(theta / 2 + n + 1) * gamma(theta / 2 + n + 2))
                    ) * ((beta ** 2 / 8) + theta / 4)

            term2 = (
                            (2 * (-1) ** n * gamma(theta + 1)) /
                            (gamma(theta / 2 + n) * gamma(theta / 2 + n + 1))
                    ) * (1 - beta ** 2 / 4)

            m_n = term1 + term2

        mask_coefficients.append(m_n)

    return mask_coefficients


# Fractional Edge Detection with Custom Mask
def fractional_edge_loss(gt, render, phi=0.5, theta=1.5, beta=3, n_terms=3):
    """
    Compute fractional edge loss between ground truth and rendered image using custom mask.
    gt: Ground truth image (grayscale).
    render: Rendered image (grayscale).
    phi: FrFT rotation angle.
    theta: Order of derivative operator.
    beta: Input parameter for mask calculation.
    n_terms: Number of terms in the mask.
    """
    # Preprocessing: Bilateral Filter for noise reduction
    gt = preprocess_image(gt)
    render = preprocess_image(render)
    gt_p = cv2.bilateralFilter(gt, d=5, sigmaColor=75, sigmaSpace=75)
    render_p = cv2.bilateralFilter(render, d=5, sigmaColor=75, sigmaSpace=75)

    # Apply FrFT to ground truth and rendered image
    gt_F = frft(gt_p, phi)
    render_F = frft(render_p, phi)

    # Compute Riesz transform for fractional derivative mask
    mask_coeffs = calculate_mask_coefficients(theta, beta, n_terms)
    riesz_mask = np.zeros_like(gt_p, dtype=np.float64)

    # Combine mask coefficients to form the full mask
    for idx, coeff in enumerate(mask_coeffs):
        riesz_mask += coeff * gaussian_filter(gt_p, sigma=(idx + 1))

    # Apply FrFT to the Riesz transform results
    gt_RF = frft(riesz_mask, phi)
    render_RF = frft(riesz_mask, phi)

    # Modulate with phase factor
    n = np.arange(gt.shape[0])
    modulation = np.exp(-1j * np.pi * n ** 2 * np.cos(phi))
    gt_M = gt_F * gt_RF * modulation
    render_M = render_F * render_RF * modulation

    # Inverse FrFT to get processed edge-detected images
    gt_Im = ifrft(gt_M, phi)
    render_Im = ifrft(render_M, phi)

    # Compute gradient images
    def compute_gradient(image):
        dx = np.gradient(image, axis=0)
        dy = np.gradient(image, axis=1)
        gradient = np.sqrt(dx ** 2 + dy ** 2)
        return gradient

    gt_G = compute_gradient(gt_Im)
    render_G = compute_gradient(render_Im)

    # Compute loss as mean squared difference of edge gradients
    loss = np.mean((gt_G - render_G) ** 2)
    return loss


# 娣诲姞鐩告満骞虫粦鎹熷け鍑芥暟
def compute_camera_smoothness_loss(rots, transls, weight_rot=1.0, weight_transl=2.0):
    """
    璁＄畻鐩告満杞ㄨ抗鐨勫钩婊戝害鎹熷け

    Args:
        rots: 鏃嬭浆鐭╅樀 [B, N, 3, 3]
        transls: 骞崇Щ鍚戦噺 [B, N, 3]
        weight_rot: 鏃嬭浆骞虫粦搴︾殑鏉冮噸
        weight_transl: 骞崇Щ骞虫粦搴︾殑鏉冮噸

    Returns:
        smoothness_loss: 骞虫粦搴︽崯澶?    """
    # rots = rots.clone()
    # transls = transls.clone()
    # 璁＄畻鏃嬭浆鐨勫姞閫熷害鎹熷け
    r_accel_loss = compute_accel_loss(rots)
    # 璁＄畻骞崇Щ鐨勫姞閫熷害鎹熷け
    t_accel_loss = compute_accel_loss(transls)
    # 鍔犳潈缁勫悎
    return r_accel_loss * weight_rot + t_accel_loss * weight_transl


def compute_accel_loss(data):
    """
    璁＄畻鍔犻€熷害鎹熷け

    Args:
        data: 杈撳叆鏁版嵁 [B, N, D] 鎴?[B, N, D1, D2]

    Returns:
        loss: 鍔犻€熷害鎹熷け
    """
    # 璁＄畻涓績宸垎鍔犻€熷害: 2*x_t - x_{t-1} - x_{t+1}
    accel = 2 * data[:, 1:-1] - data[:, :-2] - data[:, 2:]
    # 璁＄畻鍔犻€熷害鐨勮寖鏁板苟鍙栧钩鍧?    loss = accel.norm(dim=-1).mean()
    return loss

class FlowLoss(nn.Module):
    def __init__(self,weight = "raft_small",device = 'cuda'):
        super(FlowLoss, self).__init__()
        self.device = device
        self.transforms = None
        try:
            if weight == 'raft_large':
                if hasattr(optical_flow, "Raft_Large_Weights"):
                    weights = optical_flow.Raft_Large_Weights.DEFAULT
                    self.transforms = weights.transforms()
                    self.model = optical_flow.raft_large(weights=weights, progress=True)
                else:
                    self.model = optical_flow.raft_large(pretrained=True,progress=True)
            else:
                if hasattr(optical_flow, "Raft_Small_Weights"):
                    weights = optical_flow.Raft_Small_Weights.DEFAULT
                    self.transforms = weights.transforms()
                    self.model = optical_flow.raft_small(weights=weights, progress=True)
                else:
                    self.model = optical_flow.raft_small(pretrained=True,progress=True)
            self.model.to(device)
            self.model.eval()

            #鍐荤粨鍙傛暟
            for param in self.model.parameters():
                param.requires_grad = False

            self.raft_available = True
            print(f"鍔犺浇鎴愬姛锛屾ā鍨嬩负:{weight}")
        except Exception:
            self.raft_available = False
            print("鍔犺浇澶辫触")
    def compute_optical_flow(self,image,image_next):
        """
        浣跨敤RAFT璁＄畻鐩搁偦鍥惧儚甯т箣闂寸殑鍏夋祦鎹熷け
        Args:鐩搁偦涓ゅ抚鍥惧儚
            image: [B锛?,H锛學]
            image_next: [B锛?,H锛學]
        Returns:
        """
        if not self.raft_available:
            return None
        #杈撳叆鏍煎紡銆怋锛?,H锛學銆?        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image_next.dim() == 3:
            image_next = image_next.unsqueeze(0)
        #纭繚鍥惧儚鑼冨洿[0-1]
        image = image.float()
        image_next = image_next.float()
        if image.max() > 1.0:
            image = image/255.0
        if image_next.max() > 1.0:
            image_next = image_next/255.0
        image = image.clamp(0.0, 1.0)
        image_next = image_next.clamp(0.0, 1.0)
        if self.transforms is not None:
            image, image_next = self.transforms(image, image_next)
        else:
            image = image * 2.0 - 1.0
            image_next = image_next * 2.0 - 1.0
        #InputPadder灏嗗浘鍍忓～鍏呬负8鐨勫€嶆暟
        padder = InputPadder(image.shape)
        image_padder, image_next_padder = padder.pad(image, image_next)
        with torch.no_grad():
            flow_prediction = self.model(image_padder, image_next_padder)
            #torchvision鐨凴AFT棰勬祴灏嗕細杩斿洖涓€涓娴嬭〃鏍硷紝浣跨敤鏈€鍚庝竴涓渶绮剧粏鐨勮繘琛岄娴?            flow = flow_prediction[-1]
        flow = padder.unpad(flow)
        return flow

    def forward(self, image,image_next,reproj_flow,valid_mask=None):
        """
        璁＄畻鎶曞奖娴佸拰鍏夋祦涔嬮棿鐨勬崯澶?        Args:
            image: 绗竴甯у浘鍍廩B,3,H,W]鎴朳3,H,W]
            image_next: 绗簩甯у浘鍍廩B,3,H,W]鎴朳3,H,W]
            reproj_flow: 鎶曞奖娴併€怘锛學锛?銆?            valid_mask: 鏈夋晥鍖哄煙鐨勬帺鐮?
        Returns:
        """
        if not self.raft_available:
            return torch.tensor(0.0,device=reproj_flow.device), None
        #鑾峰彇鎶曞奖娴佺殑灏哄
        H,W = reproj_flow.shape[:2]
        #璁＄畻鍏夋祦[B,2,H,W]
        optical_flow = self.compute_optical_flow(image,image_next)
        if optical_flow is None:
            return torch.tensor(0.0,device=reproj_flow.device), None
        if optical_flow.shape[-2] !=H or optical_flow.shape[-1] !=W:
            scale_y = H / max(1, optical_flow.shape[-2])
            scale_x = W / max(1, optical_flow.shape[-1])
            optical_flow = F.interpolate(
                optical_flow, size=(H, W), mode='bilinear', align_corners=True)
            optical_flow[:, 0] *= scale_x
            optical_flow[:, 1] *= scale_y
        #杞崲鎶曞奖娴?[1,2,H,W]浠ュ尮閰嶅厜瀛︽祦
        reproj_flow = reproj_flow.permute(2,0,1).unsqueeze(0)
        #璁＄畻鎹熷け
        if valid_mask is not None:
            #valid_mask->[1,1,H,W]
            valid_mask = valid_mask.unsqueeze(0).unsqueeze(0)
            #[1,1,H,W]
            flow_diff = torch.norm(reproj_flow - optical_flow,dim=1,keepdim=True)
            loss = (flow_diff*valid_mask).sum()/(valid_mask.sum()+1e-8)
        else:
            loss = F.mse_loss(reproj_flow, optical_flow)
        return loss , optical_flow.squeeze(0)

    def pointwise_loss(self, image,image_next,uv0,uv1,cam_size,
                       valid_mask=None,eps=1e-3,residual_clip=None):
        if not self.raft_available:
            return torch.tensor(0.0,device=uv0.device), None
        if uv0.numel() == 0 or uv1.numel() == 0:
            return torch.tensor(0.0,device=uv0.device), None
        optical_flow = self.compute_optical_flow(image,image_next)
        if optical_flow is None:
            return torch.tensor(0.0,device=uv0.device), None
        optical_flow = optical_flow.squeeze(0)
        if valid_mask is not None:
            uv0 = uv0[valid_mask]
            uv1 = uv1[valid_mask]
        if uv0.shape[0] == 0:
            return torch.tensor(0.0,device=optical_flow.device), optical_flow
        sampled_flow = sample_flow_at_points(optical_flow, uv0, cam_size)
        reproj_flow = uv1 - uv0
        residual = reproj_flow - sampled_flow
        per_point = torch.sqrt(torch.sum(residual ** 2, dim=-1) + eps * eps)
        if residual_clip is not None and residual_clip > 0:
            keep = per_point <= residual_clip
            if keep.any():
                per_point = per_point[keep]
            else:
                return torch.tensor(0.0,device=optical_flow.device), optical_flow
        return per_point.mean(), optical_flow

class InputPadder:
    """
    濉厖涓?鐨勫€嶆暟
    """
    def __init__(self,dims):
        self.ht,self.wd = dims[-2:]
        pad_ht = (8-(self.ht%8)) % 8
        pad_wd = (8-(self.wd%8)) % 8
        self._pad = [0,pad_wd,0,pad_ht]
    def pad(self,*inputs):
        return [F.pad(x,self._pad,mode='replicate') for x in inputs]
    def unpad(self,x):
        return x[...,:self.ht,:self.wd]

def sample_flow_at_points(flow, points_uv, cam_size):
    Hc, Wc = cam_size
    if flow.dim() == 4:
        flow = flow.squeeze(0)
    Hf, Wf = flow.shape[-2], flow.shape[-1]
    if points_uv.shape[0] == 0:
        return torch.zeros((0, 2), device=flow.device, dtype=flow.dtype)
    scale_x = max(1, Wf - 1) / max(1, Wc - 1)
    scale_y = max(1, Hf - 1) / max(1, Hc - 1)
    pts_x = points_uv[:, 0] * scale_x
    pts_y = points_uv[:, 1] * scale_y
    grid = torch.zeros((1, points_uv.shape[0], 1, 2), device=flow.device, dtype=flow.dtype)
    grid[0, :, 0, 0] = pts_x / max(1, (Wf - 1)) * 2 - 1
    grid[0, :, 0, 1] = pts_y / max(1, (Hf - 1)) * 2 - 1
    out = F.grid_sample(flow.unsqueeze(0), grid, mode='bilinear', align_corners=True)
    out = out[0, :, :, 0].transpose(0, 1)
    return out

def compute_gaussian_pixel_flow(view_cam, next_cam, xyz, d0, d1):
    if not isinstance(d0, torch.Tensor):
        d0 = torch.zeros_like(xyz)
    if not isinstance(d1, torch.Tensor):
        d1 = torch.zeros_like(xyz)
    X0 = xyz.detach() + d0
    X1 = xyz.detach() + d1
    ones0 = torch.ones((X0.shape[0], 1), device=xyz.device)
    ones1 = torch.ones((X1.shape[0], 1), device=xyz.device)
    X0h = torch.cat([X0, ones0], dim=1)
    X1h = torch.cat([X1, ones1], dim=1)
    P0 = view_cam.full_proj_transform
    P1 = next_cam.full_proj_transform
    C0 = X0h @ P0
    C1 = X1h @ P1
    x0 = C0[:, 0] / (C0[:, 3] + 1e-8)
    y0 = C0[:, 1] / (C0[:, 3] + 1e-8)
    x1 = C1[:, 0] / (C1[:, 3] + 1e-8)
    y1 = C1[:, 1] / (C1[:, 3] + 1e-8)
    valid = (
        torch.isfinite(C0).all(dim=1)
        & torch.isfinite(C1).all(dim=1)
        & (C0[:, 2] > 0)
        & (C1[:, 2] > 0)
        & (x0 > -1.0) & (x0 < 1.0)
        & (y0 > -1.0) & (y0 < 1.0)
        & (x1 > -1.0) & (x1 < 1.0)
        & (y1 > -1.0) & (y1 < 1.0))
    u0 = (x0 * 0.5 + 0.5) * max(1, view_cam.image_width - 1)
    v0 = (y0 * 0.5 + 0.5) * max(1, view_cam.image_height - 1)
    u1 = (x1 * 0.5 + 0.5) * max(1, next_cam.image_width - 1)
    v1 = (y1 * 0.5 + 0.5) * max(1, next_cam.image_height - 1)
    uv0 = torch.stack([u0, v0], dim=1)
    uv1 = torch.stack([u1, v1], dim=1)
    return uv0, uv1, valid


def caputo_motion_aware_loss(image, gt_image, motion_history, alpha=0.5, weight=0.05):
    """
    运动感知loss：使用Caputo分数阶导数作为时域导数，
    对图像差异进行加权，增强动态区域的细节保留。
    
    Args:
        image: 渲染图像 [C, H, W]
        gt_image: 真实图像 [C, H, W]
        motion_history: 运动历史列表，每个元素形状 [N, 1]
        alpha: Caputo分数阶参数 (0 < alpha < 1)
        weight: loss权重
    
    Returns:
        loss: 标量loss值
    """
    if motion_history is None or len(motion_history) < 2:
        return torch.tensor(0.0, device=image.device, requires_grad=True)
    
    # 过滤有效的历史帧（形状一致）
    valid_history = [f for f in motion_history if f.numel() > 0]
    if len(valid_history) < 2:
        return torch.tensor(0.0, device=image.device, requires_grad=True)
    
    # 计算Caputo权重：w_k = (k+1)^(1-α) - k^(1-α)
    L = len(valid_history)
    device = image.device
    idx = torch.arange(L, dtype=torch.float32, device=device)
    w = (idx + 1.0).pow(1.0 - alpha) - idx.pow(1.0 - alpha)
    w = w / w.sum().clamp_min(1e-8)  # 归一化
    
    # 堆叠历史并计算Caputo加权运动
    # 假设motion_history中的元素可以广播到图像空间
    # 这里我们计算全局的Caputo运动强度
    hist_stack = torch.stack(valid_history, dim=-1)  # [N, 1, L]
    caputo_motion = (hist_stack * w.view(1, 1, L)).sum(dim=-1)  # [N, 1]
    
    # 归一化Caputo运动到[0, 1]
    caputo_min = caputo_motion.min().clamp_min(1e-8)
    caputo_max = caputo_motion.max().clamp_min(caputo_min + 1e-8)
    caputo_norm = (caputo_motion - caputo_min) / (caputo_max - caputo_min)  # [N, 1]
    
    # 计算全局Caputo强度（用于加权整个图像loss）
    global_caputo = caputo_norm.mean()
    
    # 基础图像loss
    base_loss = l1_loss(image, gt_image)
    
    # 应用Caputo加权：高运动区域→更强的梯度
    # 这相当于对loss进行分数阶时域导数加权
    caputo_weighted_loss = base_loss * (1.0 + weight * global_caputo)
    
    return caputo_weighted_loss

