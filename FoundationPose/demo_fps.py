# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from estimater import *
from datareader import *
import argparse
import time
import statistics


def sync_cuda():
  if torch.cuda.is_available():
    torch.cuda.synchronize()


def safe_fps(seconds: float) -> float:
  if seconds <= 0:
    return float('inf')
  return 1.0 / seconds


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  code_dir = os.path.dirname(os.path.realpath(__file__))

  parser.add_argument('--mesh_file', type=str, default=f'{code_dir}/demo_data/mustard0/mesh/textured_simple.obj')
  parser.add_argument('--test_scene_dir', type=str, default=f'{code_dir}/demo_data/mustard0')
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--debug', type=int, default=1)
  parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')

  # benchmark-related options
  parser.add_argument('--benchmark', type=int, default=1, help='Enable timing benchmark')
  parser.add_argument('--warmup', type=int, default=0, help='Number of tracking frames to skip in timing statistics')
  parser.add_argument('--disable_vis', type=int, default=0, help='Disable cv2.imshow / waitKey')
  parser.add_argument('--disable_save', type=int, default=0, help='Disable saving pose txt and debug images')
  parser.add_argument('--repeat_track', type=int, default=1, help='Repeat tracking multiple times per frame for more stable timing')

  args = parser.parse_args()

  set_logging_format()
  set_seed(0)

  mesh = trimesh.load(args.mesh_file)

  debug = args.debug
  debug_dir = args.debug_dir

  os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

  to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
  bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

  scorer = ScorePredictor()
  refiner = PoseRefinePredictor()
  glctx = dr.RasterizeCudaContext()
  est = FoundationPose(
    model_pts=mesh.vertices,
    model_normals=mesh.vertex_normals,
    mesh=mesh,
    scorer=scorer,
    refiner=refiner,
    debug_dir=debug_dir,
    debug=debug,
    glctx=glctx
  )
  logging.info("estimator initialization done")

  reader = YcbineoatReader(video_dir=args.test_scene_dir, shorter_side=None, zfar=np.inf)

  register_times = []
  track_times = []
  total_times = []

  num_track_frames_measured = 0
  pose = None

  for i in range(len(reader.color_files)):
    logging.info(f'i:{i}')

    sync_cuda()
    t_total0 = time.perf_counter()

    color = reader.get_color(i)
    depth = reader.get_depth(i)

    if i == 0:
      mask = reader.get_mask(0).astype(bool)

      sync_cuda()
      t0 = time.perf_counter()

      pose = est.register(
        K=reader.K,
        rgb=color,
        depth=depth,
        ob_mask=mask,
        iteration=args.est_refine_iter
      )

      sync_cuda()
      t1 = time.perf_counter()

      register_time = t1 - t0
      register_times.append(register_time)

      logging.info(
        f'[register] time: {register_time:.6f} s, FPS: {safe_fps(register_time):.2f}'
      )

      if debug >= 3 and not args.disable_save:
        m = mesh.copy()
        m.apply_transform(pose)
        m.export(f'{debug_dir}/model_tf.obj')
        xyz_map = depth2xyzmap(depth, reader.K)
        valid = depth >= 0.001
        pcd = toOpen3dCloud(xyz_map[valid], color[valid])
        o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd)

    else:
      repeat_times = []
      pose_tmp = pose

      for rep in range(args.repeat_track):
        sync_cuda()
        t0 = time.perf_counter()

        pose_tmp = est.track_one(
          rgb=color,
          depth=depth,
          K=reader.K,
          iteration=args.track_refine_iter
        )

        sync_cuda()
        t1 = time.perf_counter()
        repeat_times.append(t1 - t0)

      pose = pose_tmp
      track_time = sum(repeat_times) / len(repeat_times)

      if (i - 1) >= args.warmup:
        track_times.append(track_time)
        num_track_frames_measured += 1

      logging.info(
        f'[track] time: {track_time:.6f} s, FPS: {safe_fps(track_time):.2f}, '
        f'repeat_track: {args.repeat_track}, warmup_applied: {(i - 1) >= args.warmup}'
      )

    center_pose = pose @ np.linalg.inv(to_origin)
    vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox)
    vis = draw_xyz_axis(
      vis,
      ob_in_cam=center_pose,
      scale=0.1,
      K=reader.K,
      thickness=3,
      transparency=0,
      is_input_rgb=True
    )

    if not args.disable_save:
      os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
      np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4, 4))

    if debug >= 1 and not args.disable_vis:
      cv2.imshow('FoundationPose', vis[..., ::-1])
      cv2.waitKey(1)

    if debug >= 2 and not args.disable_save:
      os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
      imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis)

    sync_cuda()
    t_total1 = time.perf_counter()
    total_time = t_total1 - t_total0
    total_times.append(total_time)

    logging.info(
      f'[frame total] time: {total_time:.6f} s, FPS: {safe_fps(total_time):.2f}'
    )

  print('\n' + '=' * 40)
  print('Timing Summary')
  print('=' * 40)

  if register_times:
    reg_mean = statistics.mean(register_times)
    reg_med = statistics.median(register_times)
    print(f'Register count      : {len(register_times)}')
    print(f'Register avg time   : {reg_mean:.6f} s')
    print(f'Register median time: {reg_med:.6f} s')
    print(f'Register avg FPS    : {safe_fps(reg_mean):.2f}')
    print(f'Register median FPS : {safe_fps(reg_med):.2f}')
    print('-' * 40)

  if track_times:
    track_mean = statistics.mean(track_times)
    track_med = statistics.median(track_times)
    print(f'Track count         : {len(track_times)}')
    print(f'Track avg time      : {track_mean:.6f} s')
    print(f'Track median time   : {track_med:.6f} s')
    print(f'Track avg FPS       : {safe_fps(track_mean):.2f}')
    print(f'Track median FPS    : {safe_fps(track_med):.2f}')
    print(f'Warmup frames skipped: {args.warmup}')
    print('-' * 40)
  else:
    print('Track count         : 0')
    print('No tracking frames were measured.')
    print('-' * 40)

  if total_times:
    total_mean = statistics.mean(total_times)
    total_med = statistics.median(total_times)
    print(f'Total frame count   : {len(total_times)}')
    print(f'Total avg time      : {total_mean:.6f} s')
    print(f'Total median time   : {total_med:.6f} s')
    print(f'Total avg FPS       : {safe_fps(total_mean):.2f}')
    print(f'Total median FPS    : {safe_fps(total_med):.2f}')
    print('-' * 40)

  print('Benchmark config:')
  print(f'  benchmark   : {args.benchmark}')
  print(f'  warmup      : {args.warmup}')
  print(f'  disable_vis : {args.disable_vis}')
  print(f'  disable_save: {args.disable_save}')
  print(f'  repeat_track: {args.repeat_track}')
  print('=' * 40)