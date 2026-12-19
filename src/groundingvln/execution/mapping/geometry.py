import numpy as np
import open3d as o3d
import torch


def get_pointcloud_from_depth(rgb: np.ndarray, depth: np.ndarray, intrinsic: np.ndarray):
    if len(depth.shape) == 3:
        depth = depth[:, :, 0]
    filter_z, filter_x = np.where(depth > 0)
    depth_values = depth[filter_z, filter_x]
    pixel_z = (depth.shape[0] - 1 - filter_z - intrinsic[1][2]) * depth_values / intrinsic[1][1]
    pixel_x = (filter_x - intrinsic[0][2]) * depth_values / intrinsic[0][0]
    pixel_y = depth_values
    color_values = rgb[filter_z, filter_x]
    point_values = np.stack([pixel_x, pixel_z, -pixel_y], axis=-1)
    return point_values, color_values


def translate_to_world(pointcloud, position, rotation):
    extrinsic = np.eye(4)
    extrinsic[0:3, 0:3] = rotation
    extrinsic[0:3, 3] = position
    world_points = np.matmul(
        extrinsic, np.concatenate((pointcloud, np.ones((pointcloud.shape[0], 1))), axis=-1).T
    ).T
    return world_points[:, 0:3]


def pointcloud_2d_distance(pcdA, pcdB, device="cpu"):
    pointsA = torch.tensor(pcdA.point.positions.cpu().numpy(), device=device)
    pointsA[:, 2] = 0
    pointsB = torch.tensor(pcdB.point.positions.cpu().numpy(), device=device)
    pointsB[:, 2] = 0
    cdist = torch.cdist(pointsA, pointsB)
    min_distances1, _ = cdist.min(dim=1)
    return min_distances1


def gpu_pointcloud_from_array(points, colors, device):
    pointcloud = o3d.t.geometry.PointCloud(device)
    pointcloud.point.positions = o3d.core.Tensor(
        points, dtype=o3d.core.Dtype.Float32, device=device
    )
    pointcloud.point.colors = o3d.core.Tensor(
        colors.astype(np.float32) / 255.0, dtype=o3d.core.Dtype.Float32, device=device
    )
    return pointcloud


def gpu_merge_pointcloud(pcdA, pcdB):
    if pcdA.is_empty():
        return pcdB
    if pcdB.is_empty():
        return pcdA
    return pcdA + pcdB
