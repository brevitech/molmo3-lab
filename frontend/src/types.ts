export type CapabilityMode = "understand" | "point" | "segment" | "spatial_3d" | "video";

export interface CapabilityMatrix {
  understand: boolean;
  point: boolean;
  segment: boolean;
  spatial_3d: boolean;
  video: boolean;
}

export interface HardwareInfo {
  os_name: string;
  os_version: string;
  arch: string;
  cpu_cores_logical: number;
  cpu_cores_physical: number | null;
  ram_total_gb: number;
  ram_available_gb: number;
  apple_silicon: boolean;
  metal_available: boolean;
  cuda_available: boolean;
  cuda_gpu_name: string | null;
  vulkan_available: boolean;
  ffmpeg_available: boolean;
  mlx_vlm_installed: boolean;
  recommended_backend: string;
  recommended_model_id: string;
}

export interface ModelStatus {
  id: string;
  repo_id: string;
  backend: string;
  display_name: string;
  quantization: string;
  approx_size_gb: number;
  min_ram_gb: number;
  local_dir: string;
  downloaded: boolean;
  checksums_present: boolean;
  checksums_verified: boolean | null;
  missing_files: string[];
  disk_usage_mb: number;
  downloading: boolean;
  download_error: string | null;
}

export interface PointItem {
  mm_ix: number;
  x: number;
  y: number;
  x_norm: number;
  y_norm: number;
  label: string;
  confidence?: number | null;
}

export interface MaskItem {
  mm_ix: number;
  label: string;
  size: [number, number] | null;
  area_px: number;
  png_data_url: string;
  confidence?: number | null;
}

export interface Point3DItem {
  mm_ix: number;
  x: number;
  y: number;
  x_norm: number;
  y_norm: number;
  depth_m: number;
  label?: string | null;
}

export interface NormalItem {
  mm_ix: number;
  x: number;
  y: number;
  x_norm: number;
  y_norm: number;
  nx: number | null;
  ny: number | null;
  nz: number | null;
  attainable: boolean;
  label?: string | null;
}

export interface Box3DItem {
  mm_ix: number;
  label?: string | null;
  center: [number, number, number] | null;
  size: [number, number, number] | null;
  depth_m: number | null;
  center_2d_norm: [number, number] | null;
  corners_2d_norm: number[][] | null;
  object_id?: number | null;
  time?: number | null;
}

export interface VideoTrackItem {
  mm_ix: number;
  object_id?: number | null;
  time?: number | null;
  x: number;
  y: number;
  x_norm: number;
  y_norm: number;
  label?: string | null;
}

export interface InferMetrics {
  encode_ms: number;
  total_ms: number;
  prompt_tokens: number;
  generation_tokens: number;
  decode_tok_s: number;
  peak_ram_mb: number;
  backend: string;
  device: string;
}

export interface InferResult {
  text: string;
  display_text: string;
  raw_text: string;
  points: PointItem[];
  masks: MaskItem[];
  points_3d: Point3DItem[];
  normals: NormalItem[];
  boxes_3d: Box3DItem[];
  camera: Array<{ mm_ix: number; hfov: number; vfov: number }>;
  video_tracks: VideoTrackItem[];
  frames?: Array<{ timestamp: number; index: number }>;
  metrics: InferMetrics;
}

export interface DepthMapPayload {
  width: number;
  height: number;
  min_m: number;
  max_m: number;
  heatmap_data_url: string;
  grid_w: number;
  grid_h: number;
  grid_m: number[];
  depth_ms: number;
  provider: string;
}

export interface DistanceMeasurement {
  distance_m: number;
  dx_m: number;
  dy_m: number;
  dz_m: number;
  z1_m: number;
  z2_m: number;
  p1_3d: [number, number, number];
  p2_3d: [number, number, number];
  hfov_deg: number;
  vfov_deg: number;
  x1_norm: number;
  y1_norm: number;
  x2_norm: number;
  y2_norm: number;
  label_a: string;
  label_b: string;
  fov_source: string;
  depth_ms: number;
}
