import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { ModelDialog } from "./components/ModelDialog";
import { OverlayViewport } from "./components/OverlayViewport";
import type {
  CapabilityMatrix,
  CapabilityMode,
  DepthMapPayload,
  DistanceMeasurement,
  HardwareInfo,
  InferResult,
  ModelStatus,
} from "./types";

interface ModeSpec {
  id: CapabilityMode;
  label: string;
  samplePrompt: string;
  presets: Array<{ label: string; prompt: string }>;
}

const MODE_SPECS: ModeSpec[] = [
  {
    id: "understand",
    label: "Understand",
    samplePrompt: "Describe what is in this image in detail.",
    presets: [
      { label: "Scene summary", prompt: "Describe what is in this image in detail." },
      { label: "Extract text (OCR)", prompt: "Transcribe all visible text accurately." },
      { label: "Count objects", prompt: "List and count all distinct objects in this image." },
    ],
  },
  {
    id: "point",
    label: "Point",
    samplePrompt: "Point to the main objects in this image.",
    presets: [
      { label: "Point main objects", prompt: "Point to the main objects in this image." },
      { label: "Locate people", prompt: "Point to all people visible in the scene." },
      { label: "Locate text/signs", prompt: "Point to any signs or text labels." },
    ],
  },
  {
    id: "segment",
    label: "Segment",
    samplePrompt: "Segment the main foreground object.",
    presets: [
      { label: "Foreground mask", prompt: "Segment the main foreground object." },
      { label: "Segment largest object", prompt: "Segment the largest object in the scene." },
    ],
  },
  {
    id: "spatial_3d",
    label: "Spatial 3D",
    samplePrompt: "Estimate the distance to the nearest object.",
    presets: [
      { label: "Depth estimate", prompt: "Estimate the distance to the nearest object." },
      { label: "3D bounding boxes", prompt: "Predict 3D bounding boxes for the main objects." },
      { label: "Surface normal", prompt: "Estimate the surface normal at the center of the main object." },
      { label: "Camera FOV", prompt: "Estimate the horizontal and vertical field of view of the camera." },
    ],
  },
  {
    id: "video",
    label: "Video",
    samplePrompt: "Describe what happens across these video frames.",
    presets: [
      { label: "Summarize clip", prompt: "Describe what happens across these video frames." },
      { label: "Track main object", prompt: "Track the main moving object across the video." },
      { label: "Timestamp events", prompt: "Give timestamps for the main actions in this clip." },
      { label: "Count & point", prompt: "Count and point to the primary subject in the video." },
    ],
  },
];

export function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [models, setModels] = useState<ModelStatus[]>([]);
  const [loadedModelId, setLoadedModelId] = useState<string | null>(null);
  const [depthModelId, setDepthModelId] = useState<string | null>(null);
  const [activeBackend, setActiveBackend] = useState<string | null>(null);
  const [capabilities, setCapabilities] = useState<CapabilityMatrix | null>(null);
  const [offlineMode, setOfflineMode] = useState(false);
  const [dialogOpen, setDialogOpen] = useState(false);

  const [mode, setMode] = useState<CapabilityMode>("understand");
  const [prompt, setPrompt] = useState(MODE_SPECS[0].samplePrompt);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [isVideo, setIsVideo] = useState(false);

  // Video sampling parameters
  const [maxFrames, setMaxFrames] = useState<number>(6);
  const [maxFps, setMaxFps] = useState<number>(1.0);
  const [maxTokens, setMaxTokens] = useState<number>(384);

  // Depth Anything sidecar & 3D ruler state
  const [depthMap, setDepthMap] = useState<DepthMapPayload | null>(null);
  const [measurement, setMeasurement] = useState<DistanceMeasurement | null>(null);
  const [rulerMode, setRulerMode] = useState(false);
  const [rulerDraftPoint, setRulerDraftPoint] = useState<{ x_norm: number; y_norm: number } | null>(null);
  const [objA, setObjA] = useState("mug");
  const [objB, setObjB] = useState("laptop");
  const [hfovDeg, setHfovDeg] = useState(60);
  const [autoFov, setAutoFov] = useState(true);
  const [depthBusy, setDepthBusy] = useState(false);

  const [showPoints, setShowPoints] = useState(true);
  const [showMasks, setShowMasks] = useState(true);
  const [showBoxes3D, setShowBoxes3D] = useState(true);
  const [showDepth, setShowDepth] = useState(true);
  const [outputTab, setOutputTab] = useState<"parsed" | "raw">("parsed");
  const [copied, setCopied] = useState(false);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InferResult | null>(null);

  const refreshState = useCallback(async () => {
    const [sys, mod, hlth] = await Promise.all([api.system(), api.models(), api.health()]);
    setHardware(sys.hardware);
    setModels(mod.models);
    setLoadedModelId(hlth.loaded_model_id);
    setDepthModelId(hlth.depth_model_id);
    setActiveBackend(hlth.active_backend);
    setCapabilities(hlth.capabilities);
    setOfflineMode(hlth.offline_mode);
  }, []);

  useEffect(() => {
    refreshState().catch((e) => setError(String(e)));
  }, [refreshState]);

  const handleFile = (file: File) => {
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    const vid = file.type.startsWith("video/");
    setSelectedFile(file);
    setMediaUrl(URL.createObjectURL(file));
    setIsVideo(vid);
    setResult(null);
    setDepthMap(null);
    setMeasurement(null);
    setRulerDraftPoint(null);
    setError(null);
    if (vid && mode !== "video") {
      setMode("video");
      setPrompt(MODE_SPECS.find((m) => m.id === "video")!.samplePrompt);
    } else if (!vid && mode === "video") {
      setMode("understand");
      setPrompt(MODE_SPECS[0].samplePrompt);
    }
  };

  const selectMode = (next: CapabilityMode) => {
    setMode(next);
    const spec = MODE_SPECS.find((m) => m.id === next);
    if (spec) setPrompt(spec.samplePrompt);
    if (next !== "spatial_3d") {
      setRulerMode(false);
      setRulerDraftPoint(null);
    }
  };

  const handleRun = async () => {
    if (!selectedFile) {
      setError("Upload an image or video first.");
      return;
    }
    if (!loadedModelId) {
      setDialogOpen(true);
      setError("Load a local model first in Models & Checksums.");
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const res =
        isVideo || mode === "video"
          ? await api.inferVideo({ prompt, file: selectedFile, maxFrames, maxFps, maxTokens })
          : await api.inferImage({ prompt, mode, files: [selectedFile], maxTokens });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  const handleGenerateDepth = async () => {
    if (!selectedFile || isVideo) {
      setError("Upload an image first to generate a metric depth map.");
      return;
    }
    setDepthBusy(true);
    setError(null);
    try {
      const d = await api.depthMap(selectedFile);
      setDepthMap(d);
      setShowDepth(true);
      await refreshState();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDepthBusy(false);
    }
  };

  const handleRulerClick = async (x_norm: number, y_norm: number) => {
    if (!selectedFile || isVideo) return;
    if (!rulerDraftPoint) {
      setRulerDraftPoint({ x_norm, y_norm });
      return;
    }
    const p1 = rulerDraftPoint;
    setRulerDraftPoint(null);
    setDepthBusy(true);
    setError(null);
    try {
      const res = await api.depthMeasure({
        file: selectedFile,
        x1: p1.x_norm,
        y1: p1.y_norm,
        x2: x_norm,
        y2: y_norm,
        hfovDeg,
        autoFov: false,
      });
      setDepthMap(res.depth);
      setMeasurement(res.measurement);
      setShowDepth(true);
      await refreshState();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDepthBusy(false);
    }
  };

  const handleMeasureObjects = async () => {
    if (!selectedFile || isVideo) {
      setError("Upload an image first to measure object distance.");
      return;
    }
    if (!objA.trim() || !objB.trim()) {
      setError("Enter both Object A and Object B labels.");
      return;
    }
    setDepthBusy(true);
    setError(null);
    try {
      const res = await api.depthMeasure({
        file: selectedFile,
        labelA: objA.trim(),
        labelB: objB.trim(),
        hfovDeg,
        autoFov,
      });
      setDepthMap(res.depth);
      setMeasurement(res.measurement);
      setShowDepth(true);
      await refreshState();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setDepthBusy(false);
    }
  };

  const toggleOffline = async () => {
    try {
      const res = await api.setOffline(!offlineMode);
      setOfflineMode(res.offline_mode);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const copyResult = async () => {
    if (!result && !measurement) return;
    await navigator.clipboard.writeText(
      outputTab === "raw"
        ? JSON.stringify({ result, measurement }, null, 2)
        : result?.display_text ?? "",
    );
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const currentSpec = MODE_SPECS.find((m) => m.id === mode) ?? MODE_SPECS[0];
  const hasStructured =
    result &&
    (result.points.length > 0 ||
      result.masks.length > 0 ||
      result.points_3d.length > 0 ||
      result.boxes_3d.length > 0 ||
      result.normals.length > 0 ||
      result.camera.length > 0 ||
      result.video_tracks.length > 0);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-mark" aria-hidden="true">
            <svg width="26" height="26" viewBox="0 0 26 26" fill="none">
              <rect x="2" y="2" width="22" height="22" rx="6" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="13" cy="13" r="5" stroke="currentColor" strokeWidth="1.6" />
              <circle cx="13" cy="13" r="1.8" fill="currentColor" />
            </svg>
          </div>
          <div className="brand">
            <h1>
              MOLMO3 LAB <span className="brand-sep">/</span>{" "}
              <span className="brand-sub">Explore Visual Intelligence</span>
            </h1>
            <p>Sovereign local multimodal inference · 2D grounding · segmentation · metric depth</p>
          </div>
        </div>

        <div className="topbar-meta">
          {hardware && (
            <span className="pill mono">
              {hardware.os_name} {hardware.arch} · {hardware.ram_total_gb} GB
              {hardware.metal_available ? " · Metal" : hardware.cuda_available ? ` · ${hardware.cuda_gpu_name}` : ""}
            </span>
          )}
          <span className={`pill mono ${loadedModelId ? "ok" : "warn"}`}>
            <span className={`led ${loadedModelId ? "on" : ""}`} aria-hidden="true" />
            {loadedModelId ? `${loadedModelId} (${activeBackend})` : "VLM Unloaded"}
          </span>
          <span className={`pill mono ${depthModelId ? "ok" : ""}`}>
            {depthModelId ? "Depth ONNX Ready" : "Depth Idle"}
          </span>
          <button type="button" className={`pill-btn ${offlineMode ? "ok" : ""}`} onClick={toggleOffline}>
            {offlineMode ? "Offline Lock: ON" : "Offline Lock: OFF"}
          </button>
          <button type="button" className="pill-btn" onClick={() => setDialogOpen(true)}>
            Models &amp; Checksums
          </button>
        </div>
      </header>

      <main className="workbench">
        <section className="panel stage-panel" aria-label="Visual input and overlays">
          <div className="panel-header">
            <div className="mode-tabs" role="tablist" aria-label="Capability mode">
              {MODE_SPECS.map((m) => {
                const supported = capabilities ? capabilities[m.id] : true;
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="tab"
                    aria-selected={mode === m.id}
                    disabled={!supported}
                    className={`tab ${mode === m.id ? "active" : ""}`}
                    onClick={() => selectMode(m.id)}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="stage-toolbar">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*,video/*"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
              }}
            />
            <button type="button" className="btn-subtle" onClick={() => fileInputRef.current?.click()}>
              {mode === "video" ? "Upload Video" : "Upload Image / Video"}
            </button>
            {!isVideo && selectedFile && (
              <button type="button" className="btn-subtle" disabled={depthBusy} onClick={handleGenerateDepth}>
                {depthBusy ? "Estimating Depth..." : "Depth Map"}
              </button>
            )}
            {selectedFile && (
              <button
                type="button"
                className="btn-subtle"
                onClick={() => {
                  if (mediaUrl) URL.revokeObjectURL(mediaUrl);
                  setSelectedFile(null);
                  setMediaUrl(null);
                  setIsVideo(false);
                  setResult(null);
                  setDepthMap(null);
                  setMeasurement(null);
                  setRulerDraftPoint(null);
                }}
              >
                Clear
              </button>
            )}

            <div className="layer-toggles">
              <label>
                <input type="checkbox" checked={showPoints} onChange={(e) => setShowPoints(e.target.checked)} />
                {mode === "video" || isVideo ? "Tracks" : "Points"}
              </label>
              {mode !== "video" && !isVideo && (
                <>
                  <label>
                    <input type="checkbox" checked={showMasks} onChange={(e) => setShowMasks(e.target.checked)} />
                    Masks
                  </label>
                  <label>
                    <input type="checkbox" checked={showDepth} onChange={(e) => setShowDepth(e.target.checked)} />
                    Depth
                  </label>
                </>
              )}
              <label>
                <input type="checkbox" checked={showBoxes3D} onChange={(e) => setShowBoxes3D(e.target.checked)} />
                3D Boxes
              </label>
            </div>
          </div>

          {mode === "spatial_3d" && !isVideo && (
            <div className="ruler-bar" aria-label="Depth Anything 3D ruler controls">
              <button
                type="button"
                className={`btn-subtle ${rulerMode ? "active-toggle" : ""}`}
                onClick={() => {
                  setRulerMode(!rulerMode);
                  setRulerDraftPoint(null);
                }}
              >
                {rulerMode ? "2-Point Ruler: ON" : "2-Point Ruler"}
              </button>
              <input
                className="ruler-input"
                value={objA}
                onChange={(e) => setObjA(e.target.value)}
                placeholder="Object A (e.g. mug)"
                aria-label="Object A"
              />
              <span className="dim">↔</span>
              <input
                className="ruler-input"
                value={objB}
                onChange={(e) => setObjB(e.target.value)}
                placeholder="Object B (e.g. laptop)"
                aria-label="Object B"
              />
              <label className="fov-ctl mono">
                FOV°
                <input
                  type="number"
                  min={20}
                  max={140}
                  value={hfovDeg}
                  onChange={(e) => setHfovDeg(Number(e.target.value))}
                  disabled={autoFov}
                />
              </label>
              <label className="fov-chk">
                <input type="checkbox" checked={autoFov} onChange={(e) => setAutoFov(e.target.checked)} />
                Auto FOV
              </label>
              <button type="button" className="btn-subtle" disabled={depthBusy || !selectedFile} onClick={handleMeasureObjects}>
                Measure A ↔ B
              </button>
            </div>
          )}

          {(mode === "video" || isVideo) && (
            <div className="video-controls" aria-label="Video sampling parameters">
              <label className="slider-control">
                <span>
                  Max Frames <strong className="mono">{maxFrames}</strong>
                </span>
                <input
                  type="range"
                  min={1}
                  max={12}
                  step={1}
                  value={maxFrames}
                  onChange={(e) => setMaxFrames(Number(e.target.value))}
                />
              </label>
              <label className="slider-control">
                <span>
                  Sample FPS <strong className="mono">{maxFps.toFixed(1)}</strong>
                </span>
                <input
                  type="range"
                  min={0.5}
                  max={4.0}
                  step={0.5}
                  value={maxFps}
                  onChange={(e) => setMaxFps(Number(e.target.value))}
                />
              </label>
              <span className="video-note">
                Frames resized to 378×378 (3×3 pooling). Video segmentation is unsupported in Molmo3.
              </span>
            </div>
          )}

          <OverlayViewport
            mediaUrl={mediaUrl}
            fileName={selectedFile?.name ?? null}
            isVideo={isVideo}
            result={result}
            depthMap={depthMap}
            measurement={measurement}
            showPoints={showPoints}
            showMasks={showMasks}
            showBoxes3D={showBoxes3D}
            showDepth={showDepth}
            rulerMode={rulerMode}
            rulerDraftPoint={rulerDraftPoint}
            onRulerClick={handleRulerClick}
            onFileSelected={handleFile}
          />
        </section>

        <section className="panel console-panel" aria-label="Prompt and inference output">
          <div className="section-label">
            <span>PROMPT PRESETS · {currentSpec.label.toUpperCase()}</span>
            <label className="token-select mono">
              max_tokens
              <select value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))}>
                <option value={128}>128</option>
                <option value={256}>256</option>
                <option value={384}>384</option>
                <option value={768}>768</option>
              </select>
            </label>
          </div>

          <div className="chips">
            {currentSpec.presets.map((p) => (
              <button key={p.label} type="button" className="chip" onClick={() => setPrompt(p.prompt)}>
                {p.label}
              </button>
            ))}
          </div>

          <textarea
            aria-label="Visual prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !running) {
                e.preventDefault();
                handleRun();
              }
            }}
            placeholder="Ask a question, request object coordinates, segmentation, or 3D spatial estimates..."
          />

          <div className="prompt-actions">
            <button type="button" className="primary" disabled={running} onClick={handleRun}>
              {running ? "Inferring..." : "Run Inference"}
            </button>
            <span className="shortcut mono">⌘/Ctrl + Enter</span>
            {(running || depthBusy) && <progress aria-label="Running local inference" />}
          </div>

          {error && <div className="error-banner">{error}</div>}

          <div className="output-header">
            <div className="tab-mini">
              <button
                type="button"
                className={outputTab === "parsed" ? "active" : ""}
                onClick={() => setOutputTab("parsed")}
              >
                Analysis &amp; Overlays
              </button>
              <button
                type="button"
                className={outputTab === "raw" ? "active" : ""}
                onClick={() => setOutputTab("raw")}
              >
                Raw JSON
              </button>
            </div>
            {(result || measurement) && (
              <button type="button" className="btn-subtle" onClick={copyResult}>
                {copied ? "Copied" : "Copy"}
              </button>
            )}
          </div>

          <div className="output-scroll">
            {measurement && (
              <div className="measure-card">
                <div className="card-kicker">3D OBJECT-TO-OBJECT ESTIMATE (MOLMO3 × DEPTH ANYTHING)</div>
                <div className="measure-hero mono">~{measurement.distance_m.toFixed(2)} m</div>
                <div className="measure-meta mono">
                  <span>
                    {measurement.label_a}: Z={measurement.z1_m.toFixed(2)}m
                  </span>
                  <span>
                    {measurement.label_b}: Z={measurement.z2_m.toFixed(2)}m
                  </span>
                  <span>
                    Δ=({measurement.dx_m.toFixed(2)}, {measurement.dy_m.toFixed(2)}, {measurement.dz_m.toFixed(2)}) m
                  </span>
                  <span>
                    FOV={measurement.hfov_deg}° ({measurement.fov_source})
                  </span>
                </div>
                <div className="measure-note">
                  Monocular indoor metric estimate (Hypersim scale). Uncalibrated camera FOV affects lateral ΔX/ΔY scale.
                </div>
              </div>
            )}

            {!result && !measurement ? (
              <div className="cap-grid-card">
                <div className="cap-title">VALIDATED ENGINE CAPABILITIES</div>
                <div className="cap-grid">
                  <div className="cap-item">
                    <strong>Image Understanding</strong>
                    <span>VQA, OCR &amp; scene description</span>
                  </div>
                  <div className="cap-item">
                    <strong>2D Pointing</strong>
                    <span>Exact pixel &amp; normalized coords</span>
                  </div>
                  <div className="cap-item">
                    <strong>COCO Segmentation</strong>
                    <span>Image-mode RGBA mask overlays</span>
                  </div>
                  <div className="cap-item">
                    <strong>Metric Depth &amp; 3D Ruler</strong>
                    <span>Depth Anything ONNX + Molmo3 distance</span>
                  </div>
                  <div className="cap-item">
                    <strong>Video Frames</strong>
                    <span>Sampling + timestamped point tracking</span>
                  </div>
                </div>
              </div>
            ) : outputTab === "raw" ? (
              <pre className="raw-json mono">{JSON.stringify({ result, measurement }, null, 2)}</pre>
            ) : (
              result && (
                <>
                  <div className="answer-card">
                    <div className="card-kicker">RESPONSE</div>
                    <p>{result.display_text}</p>
                  </div>

                  {hasStructured && (
                    <div className="struct-card">
                      <div className="card-kicker">STRUCTURED DETECTIONS</div>
                      <div className="struct-grid">
                        {result.points.map((p, i) => (
                          <div className="struct-item" key={`sp-${i}`}>
                            <span className="tag-badge pt">POINT</span>
                            <strong>{p.label}</strong>
                            <div className="mono">
                              ({Math.round(p.x)}, {Math.round(p.y)}) px
                            </div>
                            <div className="mono dim">
                              norm ({p.x_norm?.toFixed(3)}, {p.y_norm?.toFixed(3)})
                            </div>
                          </div>
                        ))}
                        {result.masks.map((m, i) => (
                          <div className="struct-item" key={`sm-${i}`}>
                            <span className="tag-badge seg">MASK</span>
                            <strong>{m.label}</strong>
                            <div className="mono">{m.area_px.toLocaleString()} px</div>
                            <div className="mono dim">{m.size ? `${m.size[1]}×${m.size[0]}` : ""}</div>
                          </div>
                        ))}
                        {result.points_3d.map((p, i) => (
                          <div className="struct-item" key={`s3-${i}`}>
                            <span className="tag-badge sp3">DEPTH</span>
                            <strong>{p.label ?? "3D Point"}</strong>
                            <div className="mono">{p.depth_m >= 0 ? `${p.depth_m.toFixed(2)} m` : "non-metric"}</div>
                            <div className="mono dim">
                              ({Math.round(p.x)}, {Math.round(p.y)}) px
                            </div>
                          </div>
                        ))}
                        {result.boxes_3d.map((b, i) => (
                          <div className="struct-item" key={`sb-${i}`}>
                            <span className="tag-badge sp3">3D BOX</span>
                            <strong>{b.label ?? `Object ${i + 1}`}</strong>
                            <div className="mono">{b.depth_m != null ? `${b.depth_m.toFixed(2)} m` : "n/a"}</div>
                            <div className="mono dim">
                              {b.size ? `${b.size.map((v) => v.toFixed(2)).join(" × ")} m` : "n/a"}
                            </div>
                          </div>
                        ))}
                        {result.normals.map((n, i) => (
                          <div className="struct-item" key={`sn-${i}`}>
                            <span className="tag-badge sp3">NORMAL</span>
                            <strong>{n.label ?? "Surface"}</strong>
                            <div className="mono">
                              {n.nx != null
                                ? `(${n.nx.toFixed(2)}, ${n.ny?.toFixed(2)}, ${n.nz?.toFixed(2)})`
                                : "unattainable"}
                            </div>
                          </div>
                        ))}
                        {result.camera.map((c, i) => (
                          <div className="struct-item" key={`sc-${i}`}>
                            <span className="tag-badge sp3">CAMERA</span>
                            <strong>Field of View</strong>
                            <div className="mono">
                              H {c.hfov.toFixed(1)}° · V {c.vfov.toFixed(1)}°
                            </div>
                          </div>
                        ))}
                        {result.video_tracks.map((t, i) => (
                          <div className="struct-item" key={`vt-${i}`}>
                            <span className="tag-badge vid">TRACK</span>
                            <strong>
                              {t.object_id != null ? `#${t.object_id} ` : ""}
                              {t.label ?? "target"}
                            </strong>
                            <div className="mono">
                              t={t.time != null ? `${t.time.toFixed(1)}s` : "—"} · ({Math.round(t.x)}, {Math.round(t.y)})
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )
            )}
          </div>
        </section>
      </main>

      <footer className="telemetry-bar mono">
        <div className="hud-cell">
          <span>BACKEND</span>
          <strong>{result?.metrics.backend ?? activeBackend ?? "idle"}</strong>
        </div>
        <div className="hud-cell">
          <span>DEVICE</span>
          <strong>{result?.metrics.device ?? (hardware?.metal_available ? "Apple Metal" : "—")}</strong>
        </div>
        <div className="hud-cell">
          <span>LATENCY</span>
          <strong>
            {result ? `${result.metrics.total_ms.toFixed(0)} ms` : depthMap ? `${depthMap.depth_ms.toFixed(0)} ms (depth)` : "—"}
          </strong>
        </div>
        <div className="hud-cell">
          <span>THROUGHPUT</span>
          <strong>{result ? `${result.metrics.decode_tok_s} tok/s` : "—"}</strong>
        </div>
        <div className="hud-cell">
          <span>TOKENS</span>
          <strong>
            {result ? `${result.metrics.prompt_tokens} in / ${result.metrics.generation_tokens} out` : "—"}
          </strong>
        </div>
        <div className="hud-cell">
          <span>PEAK MEMORY</span>
          <strong>{result ? `${result.metrics.peak_ram_mb} MB` : "—"}</strong>
        </div>
      </footer>

      <ModelDialog
        open={dialogOpen}
        onClose={() => setDialogOpen(false)}
        models={models}
        loadedModelId={loadedModelId}
        depthModelId={depthModelId}
        offlineMode={offlineMode}
        onRefresh={refreshState}
      />
    </div>
  );
}
