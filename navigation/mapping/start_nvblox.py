"""
Step 5: nvblox TSDF mapping.

Integrates the filtered depth of camera_frame_filter.py (same data as
/camera/filtered/points, but as image: nvblox_torch integrates depth images
projectively). The camera pose is looked up in TF at the frame's original stamp.
Publishes the occupied voxels around the camera as /nvblox/occupied_points_rgb.

Communication (rules in pipeline_io.py): one thread, no timer. Each new filtered depth image
triggers integration, the query of the occupied voxels and the publish of the point cloud; while
this runs, DDS keeps only the newest depth image. camera_info comes latched from the bridge. The
colour image for the point colours comes directly from the bridge and is looked up by the stamp
of the integrated depth (ColorByStamp); without it the points are grey. The LN reset service is
polled at every frame, so it is only served while frames arrive.

Rosbag loop: when the stamps jump back by more than JUMP_BACK_S (a looped or restarted bag),
the TF buffer and the map are cleared. Otherwise the buffer keeps the newest stamps of the
previous pass and rejects every older pose (TF_OLD_DATA), and no frame is integrated any more.
"""
import time

import links_and_nodes as ln
import numpy as np
import torch
import torch.nn.functional as F
import rclpy
from rclpy.node import Node

import tf2_ros
from tf2_ros import TransformException

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header

from cv_bridge import CvBridge

from robotutils.geom.se3 import pose2tf

from navigation.mapping.pipeline_io import (COLOR_TOPIC, FILTERED_DEPTH_TOPIC, INFO_TOPIC, ColorByStamp,
                                            StageMonitor, qos_latched, qos_trigger, stamp_sec)

from nvblox_torch.mapper import Mapper, QueryType
from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
from nvblox_torch.sensor import Sensor

JUMP_BACK_S = 1.0    # stamps older than the last one by more than this: bag looped or restarted


def make_local_offsets(half_xy: float, z_min: float, z_max: float, vs: float):
    """
    Offsets of the voxel centres relative to a grid origin that lies on a multiple of vs.
    Centres at (i + 0.5) * vs -> exactly the nvblox voxel centres.
    Returns (offsets (N, 3), grid shape (nx, ny, nz)); the order is x-y-z (meshgrid "ij"), so
    offsets.view(nx, ny, nz, 3) is the 3D grid again.
    """
    n_xy = int(round(half_xy / vs))
    ixy = torch.arange(-n_xy, n_xy, dtype=torch.float32)
    iz0, iz1 = int(np.floor(z_min / vs)), int(np.ceil(z_max / vs))
    iz = torch.arange(iz0, iz1, dtype=torch.float32)

    X, Y, Z = torch.meshgrid(ixy, ixy, iz, indexing="ij")
    offs = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
    return (offs + 0.5) * vs, X.shape          # z is already absolute here (global_frame)


def create_pointcloud2_xyzrgb(points_xyz, colors_rgb, frame_id, stamp) -> PointCloud2:
    header = Header()
    header.frame_id = frame_id
    header.stamp = stamp

    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    colors_rgb = np.asarray(colors_rgb, dtype=np.uint8)

    if points_xyz.ndim != 2 or points_xyz.shape[1] != 3:
        raise ValueError(f"Expected Nx3 points, got shape {points_xyz.shape}")
    if colors_rgb.shape != (points_xyz.shape[0], 3):
        raise ValueError(f"Expected Nx3 colors, got shape {colors_rgb.shape}")

    n = points_xyz.shape[0]

    # pack RGB into 24 bits of a float32 (PCL/RViz convention)
    r = colors_rgb[:, 0].astype(np.uint32)
    g = colors_rgb[:, 1].astype(np.uint32)
    b = colors_rgb[:, 2].astype(np.uint32)
    rgb_packed = ((r << 16) | (g << 8) | b).view(np.float32)

    data = np.empty(n, dtype=np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")]
    ))
    data["x"] = points_xyz[:, 0]
    data["y"] = points_xyz[:, 1]
    data["z"] = points_xyz[:, 2]
    data["rgb"] = rgb_packed

    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]

    return PointCloud2(
        header=header,
        height=1,
        width=n,
        is_bigendian=False,
        is_dense=True,
        point_step=16,
        row_step=16 * n,
        data=data.tobytes(),
        fields=fields,
    )


class TsdfOccupiedColoredPointCloud(Node):
    def __init__(self):
        super().__init__("nvblox_tsdf_occupied_colored_pc")

        # -------- parameters --------
        self.declare_parameter("depth_topic", FILTERED_DEPTH_TOPIC)   # camera_frame_filter.py
        self.declare_parameter("camera_info_topic", INFO_TOPIC)       # bridge, latched
        self.declare_parameter("rgb_topic", COLOR_TOPIC)              # bridge; must be registered to the depth, "" = grey

        self.declare_parameter("camera_frame", "camera")
        self.declare_parameter("global_frame", "map")

        self.declare_parameter("voxel_size", 0.02)

        # local query window around the camera (the map itself is unbounded)
        self.declare_parameter("query_half_extent_xy", 8.0)   # -> 3 x 3 m
        self.declare_parameter("query_z_range", [-0.5, 2.0])  # absolute, in global_frame

        # occupied: (w > w_min) & (dist < occ_band_vox * voxel_size)
        #   unknown (w == 0) counts as free
        #   occ_band_vox = 0.5 -> the voxel just IN FRONT of the surface counts too (no gaps in thin objects)
        #   occ_band_vox = 0.0 -> only voxels behind the surface
        self.declare_parameter("w_min", 0.5)
        self.declare_parameter("occ_band_vox", 0.5)

        # speckle filter: occupied voxels with fewer than min_neighbors occupied neighbours
        # (26-neighbourhood) are dropped. 0 = off, 1 = only fully isolated voxels.
        self.declare_parameter("min_neighbors", 1)

        self.declare_parameter("max_points", 300000)
        self.declare_parameter("tf_timeout_s", 0.02)
        self.declare_parameter("pointcloud_topic", "/nvblox/occupied_points_rgb")

        gp = lambda n: self.get_parameter(n).value
        self.depth_topic = gp("depth_topic")
        self.info_topic = gp("camera_info_topic")
        self.rgb_topic = gp("rgb_topic")
        self.camera_frame = gp("camera_frame")
        self.global_frame = gp("global_frame")
        self.voxel_size = float(gp("voxel_size"))
        self.half_xy = float(gp("query_half_extent_xy"))
        z_min, z_max = (float(v) for v in gp("query_z_range"))
        self.w_min = float(gp("w_min"))
        self.occ_thresh_m = float(gp("occ_band_vox")) * self.voxel_size
        self.min_neighbors = int(gp("min_neighbors"))
        self.max_points = int(gp("max_points"))
        self.tf_timeout_s = float(gp("tf_timeout_s"))
        self.pc_topic = gp("pointcloud_topic")

        # -------- TF --------
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # -------- ROS IO --------
        self.bridge = CvBridge()
        self.sub_info = self.create_subscription(CameraInfo, self.info_topic, self.on_info, qos_latched())
        self.sub_depth = self.create_subscription(Image, self.depth_topic, self.on_depth, qos_trigger())
        self.colors = ColorByStamp(self, self.rgb_topic) if self.rgb_topic else None
        self.monitor = StageMonitor(self.get_logger().info, "nvblox")
        self.pub_pc = self.create_publisher(PointCloud2, self.pc_topic, 1)

        # -------- nvblox --------
        self.sensor: Sensor | None = None
        self.mapper = Mapper(
            voxel_sizes_m=[self.voxel_size],
            integrator_types=ProjectiveIntegratorType.TSDF,
        )

        #------ reset map service -----
        self.ln_clnt = ln.client("NvbloxResetService", [])
        reset_svc = self.ln_clnt.get_service_provider("nvblox.reset_map", "navigation/reset_map_svc")
        reset_svc.set_handler(self._svc_reset_map)
        reset_svc.do_register()

        # precompute the local offsets once on the GPU
        self.local_offsets, self.grid_shape = make_local_offsets(self.half_xy, z_min, z_max, self.voxel_size)
        self.local_offsets = self.local_offsets.to("cuda")
        self.get_logger().info(f"Query window: {self.local_offsets.shape[0] / 1e6:.1f} Mio. points")

        # Zustand
        self.last_T_wc: torch.Tensor | None = None
        self.last_stamp = None
        self.fx = self.fy = self.cx = self.cy = None
        self._depth_gpu: torch.Tensor | None = None
        self._depth_cpu_pinned: torch.Tensor | None = None


    # ------------------------------------------------------------------
    def on_info(self, msg: CameraInfo):
        K = np.array(msg.k, dtype=np.float32).reshape(3, 3)
        self.fx, self.fy, self.cx, self.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        self.sensor = Sensor.from_camera(fu=self.fx, fv=self.fy, cu=self.cx, cv=self.cy,
                                         width=int(msg.width), height=int(msg.height))
        self.get_logger().info("CameraInfo OK")
        self.destroy_subscription(self.sub_info)

    def lookup_T_global_cam(self, stamp):
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.global_frame, self.camera_frame, stamp,
                timeout=rclpy.duration.Duration(seconds=self.tf_timeout_s))
        except TransformException:
            return None
        t = tf_msg.transform.translation
        r = tf_msg.transform.rotation
        pose = np.array([t.x, t.y, t.z, r.x, r.y, r.z, r.w], dtype=np.float64)
        return torch.from_numpy(pose2tf(pose).astype(np.float32))

    def _ensure_depth_buffers(self, h: int, w: int):
        if self._depth_gpu is None:
            self._depth_cpu_pinned = torch.empty((h, w), dtype=torch.float32, pin_memory=True)
            self._depth_gpu = torch.empty((h, w), dtype=torch.float32, device="cuda")

    # ---- trigger: every new depth image is integrated once, then the map is published ----
    def on_depth(self, msg: Image):
        self.ln_clnt.wait_and_handle_service_group_requests(None, 0)   # reset service, non-blocking
        self.monitor.received()
        if self.sensor is None or msg.header.stamp == self.last_stamp:
            return
        if self.last_stamp is not None and \
                stamp_sec(msg.header.stamp) < stamp_sec(self.last_stamp) - JUMP_BACK_S:
            self.restart()
        T_wc = self.lookup_T_global_cam(msg.header.stamp)
        if T_wc is None:
            self.monitor.count("no_tf")
            return
        t0 = time.perf_counter()

        depth_mm = self.bridge.imgmsg_to_cv2(msg, desired_encoding="16UC1")
        self._ensure_depth_buffers(*depth_mm.shape[:2])
        self._depth_cpu_pinned.copy_(torch.from_numpy(depth_mm.astype(np.float32) * 0.001))
        self._depth_gpu.copy_(self._depth_cpu_pinned, non_blocking=True)

        self.mapper.add_depth_frame(self._depth_gpu, T_wc, self.sensor, mapper_id=0)
        self.last_stamp = msg.header.stamp
        self.last_T_wc = T_wc
        t1 = time.perf_counter()
        self.publish_map(msg.header.stamp)
        self.monitor.published(msg.header.stamp, integrate=1000 * (t1 - t0),
                               query=1000 * (time.perf_counter() - t1))

    # ---- Abfrage + Publish ----
    def _colorize(self, pts: np.ndarray, rgb_img: np.ndarray, T_wc: torch.Tensor) -> np.ndarray:
        """Only points in the current field of view get a colour, the rest stays grey."""
        colors = np.full((pts.shape[0], 3), 180, dtype=np.uint8)
        H, W = rgb_img.shape[:2]
        T_cw = torch.linalg.inv(T_wc)
        p = torch.from_numpy(pts)
        pc = p @ T_cw[:3, :3].T + T_cw[:3, 3]
        Z = pc[:, 2]
        valid = Z > 0.1
        u = (self.fx * pc[:, 0] / Z + self.cx).long()
        v = (self.fy * pc[:, 1] / Z + self.cy).long()
        valid &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        vm = valid.numpy()
        if vm.any():
            colors[vm] = rgb_img[v[valid].numpy(), u[valid].numpy()]
        return colors

    def restart(self):
        """Stamps jumped back (rosbag loop): forget the poses and the map of the previous pass."""
        self.tf_buffer.clear()
        self.mapper.clear(mapper_id=0)
        self.last_stamp = self.last_T_wc = None
        self.get_logger().info("stamps jumped back (rosbag loop?): TF buffer and map cleared")

    def _svc_reset_map(self, svc, req, resp):
        try:
            self.mapper.clear(mapper_id=0)
            self.get_logger().info("nvblox map cleared")
            resp.error_message = ""
        except Exception as e:
            resp.error_message = str(e)
        finally:
            svc.respond()

    def _remove_speckles(self, occupied: torch.Tensor) -> torch.Tensor:
        """Remove isolated voxels: count neighbours with a 3x3x3 mean on the GPU.

        One pooling over the query grid (~5 M voxels) takes less than a millisecond on the GPU,
        small against query_layer. Voxels at the window border have fewer neighbours and drop
        out slightly more easily there.
        """
        occ = occupied.view(1, 1, *self.grid_shape).to(torch.float16)
        n_nb = F.avg_pool3d(occ, 3, stride=1, padding=1, count_include_pad=True) * 27 - occ
        return occupied & (n_nb.view(-1) > self.min_neighbors - 0.5)

    def publish_map(self, stamp):
        if self.last_T_wc is None:
            return
        T_wc = self.last_T_wc

        # snap the grid origin to the voxel raster (xy only, z is absolute)
        vs = self.voxel_size
        cx = round(float(T_wc[0, 3]) / vs) * vs
        cy = round(float(T_wc[1, 3]) / vs) * vs
        shift = torch.tensor([cx, cy, 0.0], device="cuda")
        query_pts = self.local_offsets + shift

        out = self.mapper.query_layer(QueryType.TSDF, query_pts, mapper_id=0)
        dist, wgt = out[:, 0], out[:, 1]
        occupied = (wgt > self.w_min) & (dist < self.occ_thresh_m)   # unknown (wgt=0) -> frei
        if self.min_neighbors > 0:
            occupied = self._remove_speckles(occupied)
        idx = torch.nonzero(occupied, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return

        if idx.numel() > self.max_points:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)[: self.max_points]]

        pts = query_pts.index_select(0, idx).cpu().numpy()

        colors = np.full((pts.shape[0], 3), 180, dtype=np.uint8)
        rgb_msg = self.colors.get(stamp) if self.colors is not None else None
        if rgb_msg is not None and self.fx is not None:
            try:
                rgb_img = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
                colors = self._colorize(pts, rgb_img, T_wc)
            except Exception as e:
                self.get_logger().warn(f"Colorize failed: {e}", throttle_duration_sec=5.0)

        self.pub_pc.publish(create_pointcloud2_xyzrgb(pts, colors, self.global_frame,
                                                      self.get_clock().now().to_msg()))


def main():
    rclpy.init()
    node = TsdfOccupiedColoredPointCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
