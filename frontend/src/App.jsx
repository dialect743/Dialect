import { useCallback, useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

const PIPELINE_STAGES = [
  { key: 1, minPct: 15, label: "Stage 1: Audio" },
  { key: 2, minPct: 35, label: "Stage 2: LID" },
  { key: 3, minPct: 60, label: "Stage 3: ASR" },
  { key: 4, minPct: 80, label: "Stage 4: Norm" },
  { key: 5, minPct: 92, label: "Stage 5: TTS" },
];

const WHISPER_OPTIONS = [
  "sajilck/whisper-small-malayalam-v2",
  "openai/whisper-large-v3-turbo",
];

function formatTimer(seconds) {
  const mins = String(Math.floor(seconds / 60)).padStart(2, "0");
  const secs = String(seconds % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function formatMs(ms) {
  if (typeof ms !== "number") return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);

  // Microphone recording state
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [micError, setMicError] = useState("");
  const mediaRecorderRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerRef = useRef(null);

  // Pipeline job state
  const [jobId, setJobId] = useState(null);
  const [jobStatus, setJobStatus] = useState(null);
  const [progressPct, setProgressPct] = useState(0);
  const [stageLabel, setStageLabel] = useState("");
  const [queueMode, setQueueMode] = useState("local");
  const [result, setResult] = useState(null);
  const [submitError, setSubmitError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  // Stage 5 audio comparison toggle: 'tts' | 'conditioned' | 'input'
  const [audioCompareKind, setAudioCompareKind] = useState("tts");

  // DPO feedback state
  const [editedStandard, setEditedStandard] = useState("");
  const [feedbackStatus, setFeedbackStatus] = useState("");
  const [isSavingFeedback, setIsSavingFeedback] = useState(false);

  // Tab switcher: 'pipeline' | 'collector'
  const [activeTab, setActiveTab] = useState("pipeline");

  // Dataset Collector state
  const [datasetStats, setDatasetStats] = useState(null);
  const [collectorDialect, setCollectorDialect] = useState("malabar");
  const [collectorSpeaker, setCollectorSpeaker] = useState(
    () => localStorage.getItem("dialect_collector_speaker") || "spk_01"
  );
  const [collectorVerbatim, setCollectorVerbatim] = useState("");
  const [collectorStandard, setCollectorStandard] = useState("");
  const [isPrelabeling, setIsPrelabeling] = useState(false);
  const [isSavingClip, setIsSavingClip] = useState(false);
  const [collectorNotice, setCollectorNotice] = useState("");

  // System info, history & benchmark state
  const [systemInfo, setSystemInfo] = useState(null);
  const [healthInfo, setHealthInfo] = useState(null);
  const [isSwitchingAsr, setIsSwitchingAsr] = useState(false);
  const [asrSwitchNote, setAsrSwitchNote] = useState("");
  const [recentJobs, setRecentJobs] = useState([]);
  const [showHistory, setShowHistory] = useState(false);
  const [evalReports, setEvalReports] = useState({});
  const [showBenchmarks, setShowBenchmarks] = useState(false);

  const fileInputRef = useRef(null);

  const fetchSystemAndHealth = useCallback(async () => {
    try {
      const [sysRes, healthRes] = await Promise.all([
        fetch(`${API_BASE}/api/system/info`),
        fetch(`${API_BASE}/api/health`),
      ]);
      if (sysRes.ok) setSystemInfo(await sysRes.json());
      if (healthRes.ok) setHealthInfo(await healthRes.json());
    } catch {
      // Backend may be starting up
    }
  }, []);

  const fetchRecentJobs = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/jobs?limit=20`);
      if (res.ok) {
        const data = await res.json();
        setRecentJobs(data.jobs || []);
      }
    } catch {
      // ignore
    }
  }, []);

  const fetchEvalReports = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/eval-report`);
      if (res.ok) {
        const data = await res.json();
        setEvalReports(data.reports || {});
      }
    } catch {
      // ignore
    }
  }, []);

  const fetchDatasetStats = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/dataset/stats`);
      if (res.ok) {
        setDatasetStats(await res.json());
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchSystemAndHealth();
    fetchRecentJobs();
    fetchEvalReports();
    fetchDatasetStats();
  }, [fetchSystemAndHealth, fetchRecentJobs, fetchEvalReports, fetchDatasetStats]);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaStreamRef.current) {
        mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  // Poll GET /api/status/{job_id} every 1 second while queued/processing
  useEffect(() => {
    if (!jobId || jobStatus === "completed" || jobStatus === "failed") {
      return;
    }

    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/status/${jobId}`);
        if (!res.ok) {
          throw new Error(`Status check failed (${res.status})`);
        }
        const data = await res.json();
        setJobStatus(data.status);
        setProgressPct(data.progress_pct ?? 0);
        setStageLabel(data.current_stage_label || "");
        if (data.queue_mode) setQueueMode(data.queue_mode);

        if (data.status === "completed") {
          setResult(data);
          setAudioCompareKind("tts");
          setEditedStandard(data.standard_text || "");
          setFeedbackStatus("");
          fetchRecentJobs();
          fetchSystemAndHealth();
        } else if (data.status === "failed") {
          setResult(data);
          fetchRecentJobs();
        }
      } catch (err) {
        setSubmitError(err.message || "Unable to reach backend server.");
      }
    };

    const intervalId = setInterval(poll, 1000);
    return () => clearInterval(intervalId);
  }, [jobId, jobStatus, fetchRecentJobs, fetchSystemAndHealth]);

  const handleLoadPastJob = async (pastJobId) => {
    try {
      const res = await fetch(`${API_BASE}/api/status/${pastJobId}`);
      if (!res.ok) return;
      const data = await res.json();
      setJobId(data.job_id);
      setJobStatus(data.status);
      setProgressPct(data.progress_pct ?? (data.status === "completed" ? 100 : 0));
      setStageLabel(data.current_stage_label || "");
      setQueueMode(data.queue_mode || "local");
      setResult(data);
      setAudioCompareKind("tts");
      setEditedStandard(data.standard_text || "");
      setFeedbackStatus("");
      setSubmitError("");
    } catch {
      // ignore
    }
  };

  const handleSwitchAsr = async (nextBackbone) => {
    setIsSwitchingAsr(true);
    setAsrSwitchNote("");
    try {
      const res = await fetch(`${API_BASE}/api/system/asr-switch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backbone: nextBackbone }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to switch Whisper backbone.");
      }
      setSystemInfo(data.system);
      if (nextBackbone.includes("large-v3-turbo")) {
        setAsrSwitchNote(
          "Note: large-v3-turbo is heavy on <=4 GB VRAM; weights will lazy-load on the next job."
        );
      } else {
        setAsrSwitchNote("Switched Whisper backbone cleanly.");
      }
    } catch (err) {
      setAsrSwitchNote(`Switch error: ${err.message}`);
    } finally {
      setIsSwitchingAsr(false);
    }
  };

  const handleFileChosen = (file) => {
    if (!file) return;
    const lower = file.name.toLowerCase();
    const valid =
      lower.endsWith(".wav") || lower.endsWith(".mp3") || lower.endsWith(".webm");
    if (!valid) {
      setSubmitError("Please select a .wav, .mp3, or .webm audio file.");
      return;
    }
    setSubmitError("");
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleFileChosen(file);
  };

  const startRecording = async () => {
    setMicError("");
    setSubmitError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const mimeType = MediaRecorder.isTypeSupported("audio/webm")
        ? "audio/webm"
        : "";
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        const recordedFile = new File([blob], "mic_recording.webm", {
          type: blob.type,
        });
        setSelectedFile(recordedFile);
        stream.getTracks().forEach((t) => t.stop());
        mediaStreamRef.current = null;
      };

      recorder.start();
      mediaRecorderRef.current = recorder;
      setRecordSeconds(0);
      setIsRecording(true);
      timerRef.current = setInterval(() => {
        setRecordSeconds((prev) => prev + 1);
      }, 1000);
    } catch {
      setMicError(
        "Microphone access denied or unavailable. You can still upload a WAV/MP3/WEBM file."
      );
    }
  };

  const stopRecording = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      mediaRecorderRef.current.stop();
    }
    setIsRecording(false);
  };

  const handleProcessAudio = async () => {
    if (!selectedFile) return;
    setIsSubmitting(true);
    setSubmitError("");
    setResult(null);
    setFeedbackStatus("");
    setProgressPct(0);
    setStageLabel("Queued");

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const res = await fetch(`${API_BASE}/api/process`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to start audio processing.");
      }

      setJobId(data.job_id);
      setJobStatus(data.status || "queued");
      setQueueMode(data.queue_mode || "local");
    } catch (err) {
      setSubmitError(err.message || "Error uploading audio to backend.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleSaveFeedback = async () => {
    if (!result || !jobId) return;
    setIsSavingFeedback(true);
    setFeedbackStatus("");

    try {
      const res = await fetch(`${API_BASE}/api/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          verbatim_input: result.verbatim_text,
          chosen_standard: editedStandard.trim() || result.standard_text,
          rejected_standard: result.standard_text,
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Could not save DPO feedback.");
      }
      setFeedbackStatus(
        `Saved preference pair (#${data.feedback_id}) for offline DPO training.`
      );
    } catch (err) {
      setFeedbackStatus(`Error: ${err.message}`);
    } finally {
      setIsSavingFeedback(false);
    }
  };

  const handlePrelabelClip = async () => {
    if (!selectedFile) return;
    setIsPrelabeling(true);
    setCollectorNotice("");
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      const res = await fetch(`${API_BASE}/api/dataset/prelabel`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Pre-labeling failed.");
      setCollectorVerbatim(data.draft_verbatim_text || "");
      setCollectorNotice(`Draft transcript generated (${data.duration_sec}s).`);
    } catch (err) {
      setCollectorNotice(`Error: ${err.message}`);
    } finally {
      setIsPrelabeling(false);
    }
  };

  const handleSaveDatasetClip = async () => {
    if (!selectedFile || !collectorSpeaker.trim() || !collectorVerbatim.trim()) return;
    setIsSavingClip(true);
    setCollectorNotice("");
    localStorage.setItem("dialect_collector_speaker", collectorSpeaker.trim());
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("dialect", collectorDialect);
      fd.append("speaker_id", collectorSpeaker.trim());
      fd.append("verbatim_text", collectorVerbatim.trim());
      fd.append("standard_text", collectorStandard.trim());

      const res = await fetch(`${API_BASE}/api/dataset/record`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to save dataset clip.");
      setDatasetStats(data.stats);
      setSelectedFile(null);
      setCollectorVerbatim("");
      setCollectorStandard("");
      setCollectorNotice(`Saved clip -> ${data.clip.audio_path}`);
    } catch (err) {
      setCollectorNotice(`Error: ${err.message}`);
    } finally {
      setIsSavingClip(false);
    }
  };

  const activeAudioUrl = result
    ? audioCompareKind === "input"
      ? `${API_BASE}${result.input_audio_url}`
      : audioCompareKind === "conditioned"
      ? `${API_BASE}${result.conditioned_audio_url}`
      : `${API_BASE}${result.tts_audio_url || result.synthesized_audio_url}`
    : null;

  const evalReportEntries = Object.entries(evalReports);

  return (
    <div className="min-h-screen bg-slate-50 py-8 px-4 sm:px-6">
      <div className="mx-auto max-w-5xl space-y-6">
        {/* Header & System Status Bar */}
        <header className="border-b border-slate-200 pb-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
                Malayalam Dialect Speech Processing System
              </h1>
              <p className="mt-1 text-sm text-slate-600">
                Silero VAD · WavLM + BiLSTM LID · LoRA Whisper ASR · IndicBART-SS DPO · VITS TTS
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg border border-slate-300 bg-white p-0.5">
                <button
                  type="button"
                  onClick={() => setActiveTab("pipeline")}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                    activeTab === "pipeline"
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  Pipeline Studio
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setActiveTab("collector");
                    fetchDatasetStats();
                  }}
                  className={`rounded-md px-3 py-1 text-xs font-medium transition ${
                    activeTab === "collector"
                      ? "bg-slate-900 text-white"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  Dataset Collector
                </button>
              </div>
              <button
                type="button"
                onClick={() => {
                  setShowHistory((v) => !v);
                  fetchRecentJobs();
                }}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
              >
                {showHistory ? "Hide History" : `Recent Runs (${recentJobs.length})`}
              </button>
              <button
                type="button"
                onClick={() => {
                  setShowBenchmarks((v) => !v);
                  fetchEvalReports();
                }}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 transition"
              >
                {showBenchmarks ? "Hide Benchmarks" : "Benchmarks"}
              </button>
            </div>
          </div>

          {/* System Status & Dual-Whisper Switcher */}
          {systemInfo && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-2.5 text-xs shadow-sm">
              <div className="flex flex-wrap items-center gap-3 text-slate-600">
                <span>
                  Device:{" "}
                  <strong className="text-slate-900">
                    {systemInfo.gpu?.device_name || "CPU"}
                  </strong>
                  {systemInfo.gpu?.total_vram_mb
                    ? ` (${systemInfo.gpu.free_vram_mb}/${systemInfo.gpu.total_vram_mb} MB free)`
                    : ""}
                </span>
                <span>
                  Queue:{" "}
                  <strong className="uppercase text-slate-900">
                    {healthInfo?.queue_mode || (systemInfo.use_celery ? "celery" : "local")}
                  </strong>
                </span>
                <span>
                  TTS:{" "}
                  <strong className="text-slate-900">
                    {systemInfo.tts_model_id}
                  </strong>
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <label className="font-medium text-slate-700">
                  Whisper Backbone:
                </label>
                <select
                  value={systemInfo.asr_backbone_model_id}
                  disabled={systemInfo.use_celery || isSwitchingAsr}
                  title={
                    systemInfo.use_celery
                      ? "Backbone switching is disabled when USE_CELERY=true"
                      : "Switch Whisper backbone"
                  }
                  onChange={(e) => handleSwitchAsr(e.target.value)}
                  className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-800 disabled:opacity-50"
                >
                  {WHISPER_OPTIONS.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}

          {asrSwitchNote && (
            <p className="text-xs text-indigo-700">{asrSwitchNote}</p>
          )}
        </header>

        {/* Collapsible Recent Runs History Panel */}
        {showHistory && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                Recent Processing Runs
              </h2>
              <button
                type="button"
                onClick={fetchRecentJobs}
                className="text-xs font-medium text-indigo-600 hover:text-indigo-700"
              >
                Refresh
              </button>
            </div>
            {recentJobs.length === 0 ? (
              <p className="text-xs text-slate-500">No jobs recorded yet.</p>
            ) : (
              <div className="max-h-60 overflow-y-auto divide-y divide-slate-100">
                {recentJobs.map((item) => (
                  <button
                    key={item.job_id}
                    type="button"
                    onClick={() => handleLoadPastJob(item.job_id)}
                    className="w-full py-2.5 px-2 text-left hover:bg-slate-50 rounded transition flex flex-wrap items-center justify-between gap-2"
                  >
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2 text-xs">
                        <span className="font-medium text-slate-900">
                          {item.filename}
                        </span>
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                          {item.detected_dialect || item.status}
                        </span>
                        {item.asr_model_used && (
                          <span className="text-[11px] text-slate-500">
                            {item.asr_model_used}
                          </span>
                        )}
                      </div>
                      {item.standard_text && (
                        <p className="text-xs text-slate-600 truncate max-w-xl">
                          {item.standard_text}
                        </p>
                      )}
                    </div>
                    <span className="font-mono text-xs text-slate-500">
                      {formatMs(item.total_ms)}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </section>
        )}

        {/* Collapsible Benchmark Comparison View */}
        {showBenchmarks && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Benchmark Reports (storage/eval_report*.json)
            </h2>
            {evalReportEntries.length === 0 ? (
              <p className="text-xs text-slate-500">
                No eval_report*.json files found yet. Run{" "}
                <code>python scripts/evaluate_pipeline.py</code> to generate one.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3">Report File</th>
                      <th className="py-2 pr-3">Backbone</th>
                      <th className="py-2 pr-3">Stage 4 BLEU / chrF</th>
                      <th className="py-2 pr-3">Stage 5 TTS Avg</th>
                      <th className="py-2">Avg Total</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {evalReportEntries.map(([fname, rep]) => (
                      <tr key={fname}>
                        <td className="py-2 pr-3 font-mono text-slate-800">
                          {fname}
                        </td>
                        <td className="py-2 pr-3 text-slate-700">
                          {rep.asr_backbone || "—"}
                        </td>
                        <td className="py-2 pr-3 text-slate-700">
                          {rep.stage4_normalization
                            ? `${rep.stage4_normalization.bleu} / ${rep.stage4_normalization.chrf}`
                            : "—"}
                        </td>
                        <td className="py-2 pr-3 text-slate-700">
                          {rep.stage5_tts
                            ? formatMs(rep.stage5_tts.avg_tts_ms)
                            : "—"}
                        </td>
                        <td className="py-2 font-mono text-slate-800">
                          {formatMs(rep.avg_total_ms)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {/* Dataset Collector Tab */}
        {activeTab === "collector" && (
          <section className="space-y-6">
            {/* Per-dialect progress cards */}
            <div className="grid gap-4 sm:grid-cols-3">
              {["malabar", "thrissur", "travancore"].map((d) => {
                const st = datasetStats?.per_dialect?.[d] || {
                  clips: 0,
                  unique_speakers: 0,
                  total_minutes: 0,
                };
                return (
                  <div
                    key={d}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-1.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold capitalize text-slate-900">
                        {d}
                      </span>
                      {st.unique_speakers < 5 && (
                        <span className="rounded bg-amber-100 px-2 py-0.5 text-[10px] font-medium text-amber-800">
                          &lt; 5 speakers
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-slate-600">
                      <strong>{st.clips}</strong> clips ·{" "}
                      <strong>{st.unique_speakers}</strong> speakers ·{" "}
                      <strong>{st.total_minutes}</strong> min
                    </p>
                  </div>
                );
              })}
            </div>

            {datasetStats && (
              <div className="flex flex-wrap items-center justify-between rounded-lg border border-indigo-200 bg-indigo-50/70 px-4 py-2.5 text-xs text-indigo-900">
                <span>
                  Total Dataset: <strong>{datasetStats.total_clips}</strong> clips (
                  {datasetStats.missing_standard_count} missing standard text)
                </span>
                <span>
                  DPO Feedback Pairs ready for export:{" "}
                  <strong>{datasetStats.feedback_pair_count}</strong>
                </span>
              </div>
            )}

            {/* Collector Recorder + Form */}
            <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
              <h2 className="text-base font-semibold text-slate-900">
                Record or Upload Labeled Dialect Clip
              </h2>

              <div className="grid gap-4 sm:grid-cols-2">
                <div className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 p-4">
                  {!isRecording ? (
                    <button
                      type="button"
                      onClick={startRecording}
                      className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800"
                    >
                      <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
                      Record Clip
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopRecording}
                      className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700"
                    >
                      Stop ({formatTimer(recordSeconds)})
                    </button>
                  )}
                  <span className="text-xs text-slate-600 truncate max-w-[160px]">
                    {selectedFile ? selectedFile.name : "No audio ready"}
                  </span>
                </div>

                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="flex cursor-pointer items-center justify-center rounded-lg border-2 border-dashed border-slate-300 bg-slate-50 p-4 text-xs font-medium text-slate-700 hover:border-slate-400"
                >
                  Click to choose WAV / MP3 / WEBM file
                </div>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Dialect
                  </label>
                  <select
                    value={collectorDialect}
                    onChange={(e) => setCollectorDialect(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  >
                    <option value="malabar">Northern - Malabar</option>
                    <option value="thrissur">Central - Thrissur</option>
                    <option value="travancore">Southern - Travancore</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Speaker ID
                  </label>
                  <input
                    type="text"
                    value={collectorSpeaker}
                    onChange={(e) => setCollectorSpeaker(e.target.value)}
                    placeholder="e.g. spk_malabar_02"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
              </div>

              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-slate-700">
                    Verbatim Malayalam Transcript (Regional Slang)
                  </label>
                  <button
                    type="button"
                    disabled={!selectedFile || isPrelabeling}
                    onClick={handlePrelabelClip}
                    className="rounded-md border border-indigo-300 bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                  >
                    {isPrelabeling ? "Pre-filling..." : "Pre-fill Draft Transcript"}
                  </button>
                </div>
                <textarea
                  rows={2}
                  value={collectorVerbatim}
                  onChange={(e) => setCollectorVerbatim(e.target.value)}
                  placeholder="ഇയ്യ് എവടാ പോണ്?"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />

                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Standard Malayalam Normalization
                  </label>
                  <textarea
                    rows={2}
                    value={collectorStandard}
                    onChange={(e) => setCollectorStandard(e.target.value)}
                    placeholder="നീ എവിടെയാണ് പോകുന്നത്?"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3">
                <button
                  type="button"
                  disabled={
                    !selectedFile ||
                    !collectorSpeaker.trim() ||
                    !collectorVerbatim.trim() ||
                    isSavingClip
                  }
                  onClick={handleSaveDatasetClip}
                  className="rounded-lg bg-indigo-600 px-5 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:bg-slate-300"
                >
                  {isSavingClip ? "Saving..." : "Save to Dataset"}
                </button>
                {collectorNotice && (
                  <span className="text-xs font-medium text-emerald-700">
                    {collectorNotice}
                  </span>
                )}
              </div>
            </div>
          </section>
        )}

        {/* Audio Input Panel */}
        {activeTab === "pipeline" && (
        <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
          <h2 className="text-base font-semibold text-slate-900">
            1. Audio Input
          </h2>

          <div className="grid gap-4 sm:grid-cols-2">
            {/* Live Microphone Recorder */}
            <div className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/60 p-4">
              <div>
                <p className="text-sm font-medium text-slate-800">
                  Live Microphone
                </p>
                <p className="mt-0.5 text-xs text-slate-500">
                  Record Malayalam speech directly via browser MediaRecorder
                </p>
              </div>

              <div className="mt-4 flex items-center justify-between gap-3">
                {!isRecording ? (
                  <button
                    type="button"
                    onClick={startRecording}
                    className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 transition"
                  >
                    <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
                    Start Recording
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={stopRecording}
                    className="inline-flex items-center gap-2 rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700 transition"
                  >
                    <span className="h-2.5 w-2.5 rounded-sm bg-white" />
                    Stop Recording
                  </button>
                )}

                <span className="font-mono text-sm font-medium text-slate-700">
                  {formatTimer(recordSeconds)}
                </span>
              </div>

              {micError && (
                <p className="mt-2 text-xs text-rose-600">{micError}</p>
              )}
            </div>

            {/* Drag & Drop / File Picker */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-4 text-center transition ${
                isDragging
                  ? "border-indigo-500 bg-indigo-50/60"
                  : "border-slate-300 bg-slate-50/60 hover:border-slate-400"
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.webm,audio/*"
                className="hidden"
                onChange={(e) => handleFileChosen(e.target.files?.[0])}
              />
              <p className="text-sm font-medium text-slate-800">
                Drop audio file or click to browse
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supports WAV, MP3, WEBM
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
            <div className="text-sm text-slate-600">
              {selectedFile ? (
                <span>
                  Selected:{" "}
                  <strong className="font-medium text-slate-900">
                    {selectedFile.name}
                  </strong>{" "}
                  <span className="text-xs text-slate-400">
                    ({Math.max(1, Math.round(selectedFile.size / 1024))} KB)
                  </span>
                </span>
              ) : (
                <span className="text-slate-400">
                  No audio selected or recorded yet
                </span>
              )}
            </div>

            <button
              type="button"
              disabled={
                !selectedFile ||
                isSubmitting ||
                isRecording ||
                jobStatus === "queued" ||
                jobStatus === "processing"
              }
              onClick={handleProcessAudio}
              className="rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 transition"
            >
              {isSubmitting ? "Uploading..." : "Process Audio"}
            </button>
          </div>

          {submitError && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-sm text-rose-700">
              {submitError}
            </div>
          )}
        </section>
        )}

        {/* Live 5-Stage Progress Stepper */}
        {activeTab === "pipeline" && jobId && (
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  2. Pipeline Progress
                </h2>
                <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-600">
                  {queueMode}
                </span>
              </div>
              <div className="flex items-center gap-3">
                {stageLabel && (
                  <span className="text-xs font-medium text-indigo-700">
                    {stageLabel}
                  </span>
                )}
                <span className="font-mono text-xs text-slate-500">
                  {progressPct}% · {jobId.slice(0, 8)}
                </span>
              </div>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
              <div
                className={`h-full transition-all duration-300 ${
                  jobStatus === "failed"
                    ? "bg-rose-500"
                    : jobStatus === "completed"
                    ? "bg-emerald-500"
                    : "bg-indigo-600"
                }`}
                style={{ width: `${Math.max(4, progressPct)}%` }}
              />
            </div>

            {jobStatus === "failed" ? (
              <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
                <strong>Failed:</strong>{" "}
                {result?.error_message || "An unexpected error occurred."}
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
                {PIPELINE_STAGES.map((st) => {
                  const isDone =
                    jobStatus === "completed" || progressPct > st.minPct;
                  const isCurrent =
                    jobStatus !== "completed" &&
                    progressPct >= st.minPct &&
                    progressPct <= st.minPct + 15;
                  return (
                    <div
                      key={st.key}
                      className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-xs font-medium ${
                        isDone
                          ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                          : isCurrent
                          ? "border-indigo-200 bg-indigo-50 text-indigo-800"
                          : "border-slate-200 bg-slate-50 text-slate-400"
                      }`}
                    >
                      <span
                        className={`h-2 w-2 rounded-full ${
                          isDone
                            ? "bg-emerald-500"
                            : isCurrent
                            ? "bg-indigo-500 animate-pulse"
                            : "bg-slate-300"
                        }`}
                      />
                      {st.label}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {/* Results Panel */}
        {activeTab === "pipeline" && jobStatus === "completed" && result && (
          <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-6">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  3. Recognition, Normalization &amp; Speech Synthesis
                </h2>
                {result.audio_stats && (
                  <p className="mt-1 text-xs text-slate-500">
                    Stage 1 Conditioning:{" "}
                    <span className="font-medium text-slate-700">
                      {result.audio_stats.original_duration_sec}s →{" "}
                      {result.audio_stats.conditioned_duration_sec}s
                    </span>{" "}
                    · {result.audio_stats.num_segments} speech segment
                    {result.audio_stats.num_segments === 1 ? "" : "s"} ·{" "}
                    {result.audio_stats.overlap_ms} ms Hann overlap
                    {result.audio_stats.vad_fallback ? " (VAD fallback)" : ""}
                  </p>
                )}
                {result.stage_timings && (
                  <p className="mt-1 text-xs text-slate-500">
                    Latency:{" "}
                    <span className="font-mono text-slate-700">
                      S1 {formatMs(result.stage_timings.stage1_ms)} · S2{" "}
                      {formatMs(result.stage_timings.stage2_ms)} · S3{" "}
                      {formatMs(result.stage_timings.stage3_ms)} · S4{" "}
                      {formatMs(result.stage_timings.stage4_ms)} · S5{" "}
                      {formatMs(result.stage_timings.stage5_ms)}
                    </span>{" "}
                    ·{" "}
                    <strong className="font-medium text-slate-800">
                      Total {formatMs(result.stage_timings.total_ms)}
                    </strong>
                  </p>
                )}
              </div>

              <div className="flex flex-col items-end gap-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center rounded-full bg-indigo-100 px-3.5 py-1 text-xs font-semibold text-indigo-800">
                    Detected Dialect: {result.detected_dialect}
                  </span>
                  {typeof result.lid_confidence === "number" && (
                    <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-700">
                      {(result.lid_confidence * 100).toFixed(1)}% confidence
                    </span>
                  )}
                </div>

                {result.lid_is_trained === false && (
                  <span className="inline-flex items-center rounded-md border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-800">
                    Untrained LID Weights (Run train_lid.py after labeling data)
                  </span>
                )}
              </div>
            </div>

            {/* Thin LID Probability Bars */}
            {result.lid_probabilities && (
              <div className="grid gap-3 rounded-lg border border-slate-100 bg-slate-50/70 p-3.5 sm:grid-cols-3">
                {[
                  { key: "malabar", label: "Malabar" },
                  { key: "thrissur", label: "Thrissur" },
                  { key: "travancore", label: "Travancore" },
                ].map((item) => {
                  const prob = Number(result.lid_probabilities[item.key] ?? 0);
                  const pct = Math.max(0, Math.min(100, prob * 100));
                  return (
                    <div key={item.key} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-slate-700">
                          {item.label}
                        </span>
                        <span className="font-mono text-slate-500">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                        <div
                          className="h-full rounded-full bg-indigo-500 transition-all"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Side-by-side comparison */}
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-lg border border-amber-200 bg-amber-50/50 p-4 space-y-2.5">
                <p className="text-xs font-semibold uppercase tracking-wide text-amber-800">
                  Level 1 Verbatim Transcript (Regional Slang)
                </p>
                <p className="text-lg font-medium leading-relaxed text-slate-900">
                  {result.verbatim_text}
                </p>
                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  {result.asr_model_used && (
                    <span className="inline-flex items-center rounded bg-white/90 px-2 py-0.5 text-[11px] font-medium text-slate-600 border border-amber-200/80">
                      {result.asr_model_used}
                    </span>
                  )}
                  {result.lora_adapter_used && (
                    <span className="inline-flex items-center rounded bg-white/90 px-2 py-0.5 text-[11px] font-mono text-slate-700 border border-amber-200/80">
                      {result.lora_adapter_used}
                    </span>
                  )}
                  {result.lora_fallback_used && (
                    <span className="inline-flex items-center rounded bg-slate-200/80 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                      LoRA Fallback (Base Whisper)
                    </span>
                  )}
                  {result.adapter_is_trained === false && (
                    <span className="inline-flex items-center rounded border border-amber-300 bg-amber-100/80 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                      Untrained LoRA Adapter (Run train_asr_lora.py)
                    </span>
                  )}
                </div>
              </div>

              <div className="rounded-lg border border-emerald-200 bg-emerald-50/50 p-4 space-y-2.5">
                <p className="text-xs font-semibold uppercase tracking-wide text-emerald-800">
                  Standard Literary Malayalam (Normalized)
                </p>
                <p className="text-lg font-medium leading-relaxed text-slate-900">
                  {result.standard_text}
                </p>
                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                  {result.normalizer_stage && (
                    <span className="inline-flex items-center rounded bg-white/90 px-2 py-0.5 text-[11px] font-semibold uppercase text-emerald-800 border border-emerald-200">
                      {result.normalizer_stage}
                    </span>
                  )}
                  {result.normalizer_is_trained === false && (
                    <span className="inline-flex items-center rounded border border-amber-300 bg-amber-100/80 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                      Untrained Normalizer (Run train_normalizer_sft.py / dpo)
                    </span>
                  )}
                </div>
              </div>
            </div>

            {/* Stage 5 Standard Malayalam Speech Player Card */}
            {activeAudioUrl && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="text-xs font-semibold uppercase tracking-wide text-slate-700">
                      Stage 5 Standard Malayalam Speech
                    </p>
                    {result.tts_engine_used && (
                      <span className="rounded bg-white px-2 py-0.5 text-[11px] font-medium text-slate-600 border border-slate-200">
                        {result.tts_engine_used}
                      </span>
                    )}
                    {result.tts_model_used && (
                      <span className="rounded bg-white px-2 py-0.5 text-[11px] font-mono text-slate-600 border border-slate-200">
                        {result.tts_model_used}
                      </span>
                    )}
                    {result.tts_sample_rate && (
                      <span className="rounded bg-white px-2 py-0.5 text-[11px] text-slate-600 border border-slate-200">
                        {result.tts_sample_rate} Hz · {result.tts_duration_sec}s
                      </span>
                    )}
                    {result.tts_fallback_used && (
                      <span className="rounded border border-amber-300 bg-amber-100 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                        TTS Fallback / Mock
                      </span>
                    )}
                  </div>

                  <a
                    href={`${API_BASE}${result.tts_audio_url || result.synthesized_audio_url}`}
                    download={`${result.job_id}_tts.wav`}
                    className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100 transition"
                  >
                    Download WAV
                  </a>
                </div>

                {/* Compare Audio Mini-Toggles */}
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-500">Compare Audio:</span>
                  {[
                    { key: "input", label: "Original Input" },
                    { key: "conditioned", label: "Stage 1 Cleaned" },
                    { key: "tts", label: "Stage 5 Standard Malayalam" },
                  ].map((tab) => (
                    <button
                      key={tab.key}
                      type="button"
                      onClick={() => setAudioCompareKind(tab.key)}
                      className={`rounded-md px-2.5 py-1 font-medium transition ${
                        audioCompareKind === tab.key
                          ? "bg-indigo-600 text-white"
                          : "bg-white text-slate-700 border border-slate-200 hover:bg-slate-100"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>

                <audio controls src={activeAudioUrl} className="w-full" />
              </div>
            )}

            {/* DPO Feedback Section */}
            <div className="border-t border-slate-200 pt-5 space-y-3">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  4. Human-in-the-Loop DPO Feedback
                </h3>
                <p className="text-xs text-slate-500">
                  Edit the normalized Standard Malayalam below if needed, then save as a
                  preference pair for offline DPO alignment.
                </p>
              </div>

              <textarea
                rows={3}
                value={editedStandard}
                onChange={(e) => setEditedStandard(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-base text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              />

              <div className="flex flex-wrap items-center justify-between gap-3">
                <button
                  type="button"
                  disabled={isSavingFeedback || !editedStandard.trim()}
                  onClick={handleSaveFeedback}
                  className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white hover:bg-slate-800 disabled:bg-slate-300 transition"
                >
                  {isSavingFeedback ? "Saving..." : "Save Correction for DPO"}
                </button>

                {feedbackStatus && (
                  <span className="text-sm font-medium text-emerald-700">
                    {feedbackStatus}
                  </span>
                )}
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
