import { useRef, useState } from "react";
import type { DepthMapPayload, DistanceMeasurement, InferResult } from "../types";

interface Props {
  mediaUrl: string | null;
  fileName: string | null;
  isVideo: boolean;
  result: InferResult | null;
  depthMap: DepthMapPayload | null;
  measurement: DistanceMeasurement | null;
  showPoints: boolean;
  showMasks: boolean;
  showBoxes3D: boolean;
  showDepth: boolean;
  rulerMode: boolean;
  rulerDraftPoint: { x_norm: number; y_norm: number } | null;
  onRulerClick: (x_norm: number, y_norm: number) => void;
  onFileSelected: (file: File) => void;
}

const BOX_EDGES: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

export function OverlayViewport({
  mediaUrl,
  fileName,
  isVideo,
  result,
  depthMap,
  measurement,
  showPoints,
  showMasks,
  showBoxes3D,
  showDepth,
  rulerMode,
  rulerDraftPoint,
  onRulerClick,
  onFileSelected,
}: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const mediaWrapRef = useRef<HTMLDivElement>(null);
  const [dragOver, setDragOver] = useState(false);
  const [mediaDims, setMediaDims] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [hoverDepth, setHoverDepth] = useState<number | null>(null);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFileSelected(file);
  };

  const getNormalizedCoords = (e: React.PointerEvent<HTMLDivElement>): { x: number; y: number } | null => {
    const el = mediaWrapRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!depthMap || isVideo) {
      setHoverDepth(null);
      return;
    }
    const coords = getNormalizedCoords(e);
    if (!coords) return;
    const gx = Math.min(depthMap.grid_w - 1, Math.max(0, Math.round(coords.x * (depthMap.grid_w - 1))));
    const gy = Math.min(depthMap.grid_h - 1, Math.max(0, Math.round(coords.y * (depthMap.grid_h - 1))));
    const val = depthMap.grid_m[gy * depthMap.grid_w + gx];
    setHoverDepth(typeof val === "number" ? val : null);
  };

  const handleStageClick = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!rulerMode || isVideo) return;
    const coords = getNormalizedCoords(e);
    if (coords) onRulerClick(coords.x, coords.y);
  };

  const activeTracks =
    isVideo && result?.video_tracks.length
      ? result.video_tracks.filter(
          (t) => t.time == null || Math.abs(t.time - currentTime) <= 0.75,
        )
      : [];

  const seekTo = (timeSec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = timeSec;
      setCurrentTime(timeSec);
    }
  };

  return (
    <div className="stage-container">
      <div
        className={`viewport-dropzone ${dragOver ? "drag-over" : ""} ${rulerMode ? "ruler-active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <span className="reticle tl" aria-hidden="true" />
        <span className="reticle tr" aria-hidden="true" />
        <span className="reticle bl" aria-hidden="true" />
        <span className="reticle br" aria-hidden="true" />

        {mediaUrl && (
          <div className="stage-hud-badge">
            <span className="mono">{fileName ?? "media"}</span>
            {mediaDims && <span className="mono dim">{mediaDims}</span>}
            {hoverDepth != null && (
              <span className="mono depth-readout">Cursor: ~{hoverDepth.toFixed(2)} m</span>
            )}
            {rulerMode && (
              <span className="mono ruler-hint">
                {rulerDraftPoint ? "Click Point B" : "Click Point A"}
              </span>
            )}
          </div>
        )}

        {!mediaUrl ? (
          <div className="drop-empty">
            <div className="drop-crosshair" aria-hidden="true">
              <svg width="42" height="42" viewBox="0 0 42 42" fill="none">
                <circle cx="21" cy="21" r="14" stroke="currentColor" strokeWidth="1.2" strokeDasharray="3 3" />
                <line x1="21" y1="2" x2="21" y2="11" stroke="currentColor" strokeWidth="1.4" />
                <line x1="21" y1="31" x2="21" y2="40" stroke="currentColor" strokeWidth="1.4" />
                <line x1="2" y1="21" x2="11" y2="21" stroke="currentColor" strokeWidth="1.4" />
                <line x1="31" y1="21" x2="40" y2="21" stroke="currentColor" strokeWidth="1.4" />
                <circle cx="21" cy="21" r="2.5" fill="currentColor" />
              </svg>
            </div>
            <strong>Drop image or video onto optical stage</strong>
            <p>Supports PNG, JPEG, WebP, MP4, MOV · Processed strictly on 127.0.0.1</p>
          </div>
        ) : (
          <div
            ref={mediaWrapRef}
            className="viewport-media-wrap"
            onPointerMove={handlePointerMove}
            onPointerLeave={() => setHoverDepth(null)}
            onPointerDown={handleStageClick}
          >
            {isVideo ? (
              <video
                ref={videoRef}
                className="base-media"
                src={mediaUrl}
                controls
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setMediaDims(`${v.videoWidth}×${v.videoHeight} · ${v.duration.toFixed(1)}s`);
                }}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
              />
            ) : (
              <img
                className="base-media"
                src={mediaUrl}
                alt="Uploaded visual input"
                onLoad={(e) => {
                  const im = e.currentTarget;
                  setMediaDims(`${im.naturalWidth}×${im.naturalHeight}`);
                }}
              />
            )}

            {showDepth && !isVideo && depthMap && (
              <img
                className="mask-layer"
                src={depthMap.heatmap_data_url}
                alt="Metric depth heatmap"
              />
            )}

            {showMasks &&
              !isVideo &&
              result?.masks.map((m, idx) => (
                <img
                  key={`${m.label}-${idx}`}
                  className="mask-layer"
                  src={m.png_data_url}
                  alt={`Mask for ${m.label}`}
                />
              ))}

            {(result || measurement || rulerDraftPoint) && (
              <svg className="svg-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none">
                {showBoxes3D &&
                  result?.boxes_3d.map((box, bIdx) => {
                    const pts = box.corners_2d_norm;
                    if (!pts || pts.length !== 8) return null;
                    return (
                      <g key={`box-${bIdx}`}>
                        {BOX_EDGES.map(([a, b], eIdx) => (
                          <line
                            key={eIdx}
                            x1={pts[a][0] * 1000}
                            y1={pts[a][1] * 1000}
                            x2={pts[b][0] * 1000}
                            y2={pts[b][1] * 1000}
                            stroke="#38bdf8"
                            strokeWidth="3"
                          />
                        ))}
                      </g>
                    );
                  })}

                {showPoints &&
                  !isVideo &&
                  result?.points.map((pt, idx) => {
                    const cx = (pt.x_norm ?? 0) * 1000;
                    const cy = (pt.y_norm ?? 0) * 1000;
                    return (
                      <g key={`pt-${idx}`}>
                        <circle cx={cx} cy={cy} r="18" fill="rgba(255,79,109,0.18)" stroke="#ff4f6d" strokeWidth="2.5" />
                        <line x1={cx - 24} y1={cy} x2={cx - 10} y2={cy} stroke="#ff4f6d" strokeWidth="2.5" />
                        <line x1={cx + 10} y1={cy} x2={cx + 24} y2={cy} stroke="#ff4f6d" strokeWidth="2.5" />
                        <line x1={cx} y1={cy - 24} x2={cx} y2={cy - 10} stroke="#ff4f6d" strokeWidth="2.5" />
                        <line x1={cx} y1={cy + 10} x2={cx} y2={cy + 24} stroke="#ff4f6d" strokeWidth="2.5" />
                        <circle cx={cx} cy={cy} r="4" fill="#ffffff" />
                        <text
                          x={cx + 22}
                          y={cy - 12}
                          fill="#ffffff"
                          stroke="#090d14"
                          strokeWidth="5"
                          paintOrder="stroke"
                          fontSize="24"
                          fontWeight="600"
                        >
                          {pt.label}
                        </text>
                      </g>
                    );
                  })}

                {showPoints &&
                  isVideo &&
                  activeTracks.map((tr, idx) => {
                    const cx = (tr.x_norm ?? 0) * 1000;
                    const cy = (tr.y_norm ?? 0) * 1000;
                    return (
                      <g key={`tr-${idx}`}>
                        <circle cx={cx} cy={cy} r="18" fill="rgba(56,189,248,0.22)" stroke="#38bdf8" strokeWidth="3" />
                        <circle cx={cx} cy={cy} r="4" fill="#ffffff" />
                        <text
                          x={cx + 22}
                          y={cy - 10}
                          fill="#38bdf8"
                          stroke="#090d14"
                          strokeWidth="5"
                          paintOrder="stroke"
                          fontSize="24"
                          fontWeight="600"
                        >
                          {tr.object_id != null ? `#${tr.object_id} ` : ""}
                          {tr.label ?? "track"}
                        </text>
                      </g>
                    );
                  })}

                {showPoints &&
                  result?.points_3d.map((pt, idx) => {
                    const cx = (pt.x_norm ?? 0) * 1000;
                    const cy = (pt.y_norm ?? 0) * 1000;
                    return (
                      <g key={`pt3d-${idx}`}>
                        <circle cx={cx} cy={cy} r="12" fill="rgba(52,211,153,0.32)" stroke="#34d399" strokeWidth="3" />
                        <text
                          x={cx + 16}
                          y={cy + 6}
                          fill="#34d399"
                          stroke="#090d14"
                          strokeWidth="5"
                          paintOrder="stroke"
                          fontSize="22"
                          fontWeight="600"
                        >
                          {pt.depth_m >= 0 ? `${pt.depth_m.toFixed(2)}m` : pt.label ?? ""}
                        </text>
                      </g>
                    );
                  })}

                {rulerDraftPoint && (
                  <g>
                    <circle
                      cx={rulerDraftPoint.x_norm * 1000}
                      cy={rulerDraftPoint.y_norm * 1000}
                      r="14"
                      fill="rgba(251,191,36,0.28)"
                      stroke="#fbbf24"
                      strokeWidth="3"
                    />
                    <circle
                      cx={rulerDraftPoint.x_norm * 1000}
                      cy={rulerDraftPoint.y_norm * 1000}
                      r="4"
                      fill="#ffffff"
                    />
                  </g>
                )}

                {measurement && (
                  <g>
                    <line
                      x1={measurement.x1_norm * 1000}
                      y1={measurement.y1_norm * 1000}
                      x2={measurement.x2_norm * 1000}
                      y2={measurement.y2_norm * 1000}
                      stroke="#fbbf24"
                      strokeWidth="4"
                      strokeDasharray="10 6"
                    />
                    <circle cx={measurement.x1_norm * 1000} cy={measurement.y1_norm * 1000} r="11" fill="#fbbf24" stroke="#090d14" strokeWidth="3" />
                    <circle cx={measurement.x2_norm * 1000} cy={measurement.y2_norm * 1000} r="11" fill="#fbbf24" stroke="#090d14" strokeWidth="3" />
                    <text
                      x={measurement.x1_norm * 1000 + 16}
                      y={measurement.y1_norm * 1000 - 12}
                      fill="#fbbf24"
                      stroke="#090d14"
                      strokeWidth="5"
                      paintOrder="stroke"
                      fontSize="22"
                      fontWeight="700"
                    >
                      {measurement.label_a} ({measurement.z1_m.toFixed(2)}m)
                    </text>
                    <text
                      x={measurement.x2_norm * 1000 + 16}
                      y={measurement.y2_norm * 1000 - 12}
                      fill="#fbbf24"
                      stroke="#090d14"
                      strokeWidth="5"
                      paintOrder="stroke"
                      fontSize="22"
                      fontWeight="700"
                    >
                      {measurement.label_b} ({measurement.z2_m.toFixed(2)}m)
                    </text>
                    <text
                      x={((measurement.x1_norm + measurement.x2_norm) / 2) * 1000}
                      y={((measurement.y1_norm + measurement.y2_norm) / 2) * 1000 - 14}
                      textAnchor="middle"
                      fill="#ffffff"
                      stroke="#090d14"
                      strokeWidth="6"
                      paintOrder="stroke"
                      fontSize="28"
                      fontWeight="700"
                    >
                      ~{measurement.distance_m.toFixed(2)} m
                    </text>
                  </g>
                )}
              </svg>
            )}
          </div>
        )}
      </div>

      {!isVideo && depthMap && (
        <div className="depth-legend mono">
          <span>NEAR {depthMap.min_m.toFixed(2)}m</span>
          <div className="depth-gradient" aria-hidden="true" />
          <span>FAR {depthMap.max_m.toFixed(2)}m</span>
          <span className="dim">({depthMap.depth_ms.toFixed(0)} ms · {depthMap.provider})</span>
        </div>
      )}

      {isVideo && result?.frames && result.frames.length > 0 && (
        <div className="video-timeline" aria-label="Sampled video frames">
          <span className="timeline-label mono">SAMPLED FRAMES:</span>
          {result.frames.map((f) => {
            const hasTrack = result.video_tracks.some(
              (t) => t.time != null && Math.abs(t.time - f.timestamp) <= 0.4,
            );
            const active = Math.abs(currentTime - f.timestamp) <= 0.4;
            return (
              <button
                key={f.index}
                type="button"
                className={`timeline-pip mono ${active ? "active" : ""} ${hasTrack ? "tracked" : ""}`}
                onClick={() => seekTo(f.timestamp)}
              >
                {f.timestamp.toFixed(1)}s
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
