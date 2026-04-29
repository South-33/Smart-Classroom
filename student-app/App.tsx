import { CameraView, useCameraPermissions } from "expo-camera";
import Constants from "expo-constants";
import { StatusBar } from "expo-status-bar";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Dimensions,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View
} from "react-native";

type CaptureStep = {
  bucket: string;
  title: string;
  instruction: string;
  durationMs: number;
};

type EnrollmentCoverage = {
  bucket: string;
  accepted: number;
  target: number;
  candidate_count: number;
  completed: boolean;
};

type EnrollmentResult = {
  ok: boolean;
  status: string;
  registered_label: string;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  coverage: EnrollmentCoverage[];
};

type EnrollmentSession = {
  session_id: string;
  label: string;
  status: "waiting_for_video" | "processing" | "completed" | "failed" | string;
  video_bytes: number;
  accepted_count: number;
  target_count: number;
  saved_embedding_count: number;
  template_embedding_count: number;
  quality_score: number | null;
  latest_rejection_reason: string | null;
  error: string | null;
  coverage: EnrollmentCoverage[];
  result: EnrollmentResult | null;
};

type PreflightResult = {
  ok: boolean;
  status: "ready" | "adjust" | "bad";
  prompt: string;
  reason: string | null;
  quality_score: number | null;
  metrics: {
    face_confidence?: number;
    blur_score?: number;
    brightness_score?: number;
    face_size?: number;
    pose_bucket?: string | null;
    pose_verified?: boolean;
  };
};

type CapturedEnrollmentFrame = {
  uri: string;
  timestampMs: number;
};

const CAPTURE_STEPS: CaptureStep[] = [
  { bucket: "frontal", title: "Center your face", instruction: "Look forward and hold steady", durationMs: 2600 },
  { bucket: "left", title: "Turn left", instruction: "Move your head slowly to the left", durationMs: 2600 },
  { bucket: "right", title: "Turn right", instruction: "Move your head slowly to the right", durationMs: 2600 },
  { bucket: "vertical", title: "Tilt slightly", instruction: "Tilt up or down, then hold", durationMs: 1900 },
  { bucket: "depth", title: "Change distance", instruction: "Move a little closer or farther", durationMs: 1900 }
];

function inferApiBaseFromExpo(): string {
  const configured = process.env.EXPO_PUBLIC_API_BASE;
  if (configured) return configured;
  const hostUri =
    Constants.expoConfig?.hostUri ??
    Constants.manifest2?.extra?.expoClient?.hostUri ??
    "";
  const host = String(hostUri).split(":")[0];
  if (host && host !== "localhost" && host !== "127.0.0.1") {
    return `http://${host}:8000`;
  }
  return "http://YOUR_LAPTOP_IP:8000";
}

const DEFAULT_API_BASE = inferApiBaseFromExpo();
const { width: SCREEN_WIDTH } = Dimensions.get("window");
const GUIDE_SIZE = Math.min(SCREEN_WIDTH * 0.76, 330);
const TICK_COUNT = 64;

function formatBucket(bucket: string): string {
  if (bucket === "frontal") return "Frontal";
  if (bucket === "left") return "Left";
  if (bucket === "right") return "Right";
  if (bucket === "vertical") return "Tilt";
  if (bucket === "depth") return "Depth";
  return bucket;
}

function buildTimeline(): Array<{ bucket: string; start_ms: number; end_ms: number }> {
  let cursor = 0;
  return CAPTURE_STEPS.map((step) => {
    const startMs = cursor;
    cursor += step.durationMs;
    return { bucket: step.bucket, start_ms: startMs, end_ms: cursor };
  });
}

export default function App() {
  const cameraRef = useRef<CameraView | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const captureIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const startedAtRef = useRef<number | null>(null);
  const recordingRef = useRef(false);
  const finishingRef = useRef(false);
  const capturedFramesRef = useRef<CapturedEnrollmentFrame[]>([]);
  const timelineRef = useRef(buildTimeline());

  const [permission, requestPermission] = useCameraPermissions();
  const [studentId, setStudentId] = useState("demo-student");
  const [apiBase, setApiBase] = useState(DEFAULT_API_BASE);
  const [cameraReady, setCameraReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [checkingFrame, setCheckingFrame] = useState(false);
  const [backendReady, setBackendReady] = useState(false);
  const [preflight, setPreflight] = useState<PreflightResult | null>(null);
  const [session, setSession] = useState<EnrollmentSession | null>(null);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [result, setResult] = useState<EnrollmentResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const totalDurationMs = useMemo(
    () => CAPTURE_STEPS.reduce((total, step) => total + step.durationMs, 0),
    []
  );

  const activeStep = useMemo(() => {
    let cursor = 0;
    for (const step of CAPTURE_STEPS) {
      const endMs = cursor + step.durationMs;
      if (elapsedMs <= endMs) {
        return { step, startMs: cursor, endMs };
      }
      cursor = endMs;
    }
    const last = CAPTURE_STEPS[CAPTURE_STEPS.length - 1];
    return { step: last, startMs: totalDurationMs - last.durationMs, endMs: totalDurationMs };
  }, [elapsedMs, totalDurationMs]);

  const progress = Math.min(1, elapsedMs / totalDurationMs);
  const stepProgress = Math.min(1, Math.max(0, (elapsedMs - activeStep.startMs) / activeStep.step.durationMs));

  useEffect(() => () => stopTimer(), []);

  useEffect(() => {
    void checkBackend();
  }, [apiBase]);

  useEffect(() => {
    if (!permission?.granted || recording || uploading) return;
    void checkCurrentFrame();
    const interval = setInterval(() => {
      void checkCurrentFrame();
    }, 2200);
    return () => clearInterval(interval);
  }, [permission?.granted, recording, uploading, apiBase]);

  useEffect(() => {
    if (!session || !["waiting_for_video", "processing"].includes(session.status)) return;
    const interval = setInterval(() => {
      void refreshSession(session.session_id);
    }, 1200);
    return () => clearInterval(interval);
  }, [session?.session_id, session?.status, apiBase]);

  function stopTimer() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  function stopFrameCapture() {
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }
  }

  function startTimer() {
    stopTimer();
    timerRef.current = setInterval(() => {
      if (startedAtRef.current === null) return;
      const nextElapsed = Date.now() - startedAtRef.current;
      setElapsedMs(nextElapsed);
      if (nextElapsed >= totalDurationMs + 350) {
        void finishRecording();
      }
    }, 80);
  }

  async function startRecording() {
    if (!cameraRef.current || !cameraReady || recordingRef.current || uploading) return;
    if (!backendReady) {
      setError("Laptop API is not reachable. Check the IP address and that FastAPI is running on port 8000.");
      return;
    }
    if (!preflight?.ok) {
      setError(preflight?.prompt ?? "Center your face and wait for the live check to pass.");
      return;
    }
    setResult(null);
    setError(null);
    setElapsedMs(0);
    timelineRef.current = buildTimeline();
    capturedFramesRef.current = [];
    finishingRef.current = false;
    startedAtRef.current = Date.now();
    recordingRef.current = true;
    setRecording(true);
    startTimer();
    await captureEnrollmentFrame();
    captureIntervalRef.current = setInterval(() => {
      void captureEnrollmentFrame();
    }, 650);
  }

  async function captureEnrollmentFrame() {
    if (!cameraRef.current || !recordingRef.current || !cameraReady || finishingRef.current) return;
    try {
      const picture = await cameraRef.current.takePictureAsync({
        quality: 0.78,
        skipProcessing: true
      });
      if (picture?.uri && startedAtRef.current !== null) {
        capturedFramesRef.current.push({
          uri: picture.uri,
          timestampMs: Date.now() - startedAtRef.current
        });
      }
    } catch {
      // Keep the guided pass moving; the next interval usually succeeds.
    }
  }

  async function finishRecording() {
    if (!recordingRef.current || finishingRef.current) return;
    finishingRef.current = true;
    stopFrameCapture();
    stopTimer();
    recordingRef.current = false;
    setRecording(false);
    if (capturedFramesRef.current.length < 6) {
      setError("Not enough frames captured. Hold the phone steady and try again.");
      finishingRef.current = false;
      return;
    }
    await uploadFrames(capturedFramesRef.current);
    finishingRef.current = false;
  }

  async function uploadFrames(frames: CapturedEnrollmentFrame[]) {
    setUploading(true);
    setError(null);
    const trimmedId = studentId.trim() || "demo-student";

    try {
      const base = apiBase.replace(/\/$/, "");
      const sessionForm = new FormData();
      sessionForm.append("label", trimmedId);
      sessionForm.append("source_name", "Expo Go student app");
      sessionForm.append("device_label", Platform.OS);
      const sessionResponse = await fetch(`${base}/api/student-enrollment/sessions`, {
        method: "POST",
        body: sessionForm
      });
      const sessionPayload = await sessionResponse.json();
      if (!sessionResponse.ok) {
        throw new Error(sessionPayload.detail ?? "Could not create enrollment session");
      }
      const createdSession = sessionPayload.session as EnrollmentSession;
      setSession(createdSession);

      const frameForm = new FormData();
      frameForm.append("challenge_timeline_json", JSON.stringify(timelineRef.current));
      frames.forEach((frame, index) => {
        frameForm.append("frames", {
          uri: frame.uri,
          name: `${trimmedId}-frame-${String(index).padStart(2, "0")}.jpg`,
          type: "image/jpeg"
        } as unknown as Blob);
      });
      const uploadResponse = await fetch(`${base}/api/student-enrollment/sessions/${createdSession.session_id}/frames`, {
        method: "POST",
        body: frameForm
      });
      const uploadPayload = await uploadResponse.json();
      if (!uploadResponse.ok) {
        throw new Error(uploadPayload.detail ?? "Server rejected enrollment frames");
      }
      setSession(uploadPayload.session as EnrollmentSession);
      await refreshSession(createdSession.session_id);
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : "Upload failed";
      setError(message);
    } finally {
      setUploading(false);
    }
  }

  async function refreshSession(sessionId: string) {
    try {
      const response = await fetch(`${apiBase.replace(/\/$/, "")}/api/student-enrollment/sessions/${sessionId}`);
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail ?? "Could not load enrollment session");
      }
      const nextSession = payload.session as EnrollmentSession;
      setSession(nextSession);
      if (nextSession.result) {
        setResult(nextSession.result);
      }
      if (nextSession.status === "failed") {
        setError(nextSession.error ?? nextSession.latest_rejection_reason ?? "Enrollment failed on the laptop.");
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : "Could not refresh session";
      setError(message);
    }
  }

  async function checkBackend() {
    if (apiBase.includes("YOUR_LAPTOP_IP")) {
      setBackendReady(false);
      setPreflight({
        ok: false,
        status: "bad",
        prompt: "Tap Use Expo IP or type the Laptop API from the station screen.",
        reason: "Laptop API is not configured.",
        quality_score: null,
        metrics: {}
      });
      return;
    }
    if (/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?/i.test(apiBase.trim())) {
      setBackendReady(false);
      setPreflight({
        ok: false,
        status: "bad",
        prompt: "Use the laptop Wi-Fi IP from the station screen, not 127.0.0.1.",
        reason: "127.0.0.1 points to this phone, not the laptop.",
        quality_score: null,
        metrics: {}
      });
      return;
    }
    try {
      const response = await fetch(`${apiBase.replace(/\/$/, "")}/api/health`);
      setBackendReady(response.ok);
      if (!response.ok) {
        setError("Laptop API did not respond healthy.");
      }
    } catch {
      setBackendReady(false);
    }
  }

  function useExpoInferredApi() {
    const nextApiBase = inferApiBaseFromExpo();
    setApiBase(nextApiBase);
    setError(null);
    setPreflight(null);
  }

  async function checkCurrentFrame() {
    if (!cameraRef.current || !cameraReady || recording || uploading || checkingFrame) return;
    setCheckingFrame(true);
    try {
      const picture = await cameraRef.current.takePictureAsync({
        quality: 0.45,
        skipProcessing: true
      });
      if (!picture?.uri) return;
      const form = new FormData();
      form.append("target_bucket", "frontal");
      form.append("frame", {
        uri: picture.uri,
        name: "preflight.jpg",
        type: "image/jpeg"
      } as unknown as Blob);
      const response = await fetch(`${apiBase.replace(/\/$/, "")}/api/student-enrollment/preflight-frame`, {
        method: "POST",
        body: form
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail ?? "Live frame check failed");
      }
      setPreflight(payload as PreflightResult);
      setBackendReady(true);
      if (error?.startsWith("Laptop API") || error?.startsWith("Live frame")) {
        setError(null);
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : "Live frame check failed";
      setPreflight({
        ok: false,
        status: "bad",
        prompt: "Live check is not connected to the laptop.",
        reason: message,
        quality_score: null,
        metrics: {}
      });
    } finally {
      setCheckingFrame(false);
    }
  }

  if (!permission) {
    return (
      <View style={styles.loadingShell}>
        <ActivityIndicator color="#6DFF8D" />
      </View>
    );
  }

  if (!permission.granted) {
    return (
      <View style={styles.permissionShell}>
        <StatusBar style="light" />
        <Text style={styles.permissionTitle}>Camera access required</Text>
        <Text style={styles.permissionCopy}>SmartCampus ID needs the front camera to record your guided enrollment clip.</Text>
        <Pressable style={styles.primaryButton} onPress={requestPermission}>
          <Text style={styles.primaryButtonText}>Allow camera</Text>
        </Pressable>
      </View>
    );
  }

  const instructionTitle = uploading
    ? session?.status === "processing" ? "Processing on laptop" : "Uploading video"
    : result
      ? result.ok
        ? "Enrollment complete"
        : "Try again"
      : recording
        ? activeStep.step.title
        : preflight?.ok
          ? "Ready to register"
          : "Live check";
  const instructionCopy = uploading
    ? session?.session_id
      ? `Session ${session.session_id} is ${session.status}`
      : "Sending the guided clip to the laptop"
    : result
      ? result.ok
        ? `${result.saved_embedding_count} templates saved for ${result.registered_label}`
        : result.latest_rejection_reason ?? "The server could not collect enough accepted samples"
      : recording
        ? activeStep.step.instruction
        : preflight?.prompt ?? "Center your face while the laptop checks this camera frame";

  return (
    <KeyboardAvoidingView style={styles.shell} behavior={Platform.OS === "ios" ? "padding" : undefined}>
      <StatusBar style="light" />
      <View style={styles.cameraStage}>
        <CameraView
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          facing="front"
          mode="picture"
          onCameraReady={() => setCameraReady(true)}
        />
        <View style={styles.shadowMask} />
        <View style={styles.topBar}>
          <Pressable onPress={() => Alert.alert("Cancel enrollment", "Close Expo Go or restart the capture when ready.")}>
            <Text style={styles.cancelText}>Cancel</Text>
          </Pressable>
          <Text style={styles.brandText}>SmartCampus ID</Text>
        </View>

        <View style={[styles.faceGuide, { width: GUIDE_SIZE, height: GUIDE_SIZE, borderRadius: GUIDE_SIZE / 2 }]}>
          <View style={[styles.faceGuideInner, recording && styles.faceGuideRecording, { borderRadius: GUIDE_SIZE / 2 }]} />
          {Array.from({ length: TICK_COUNT }).map((_, index) => {
            const active = index / TICK_COUNT <= progress;
            return (
              <View
                key={index}
                style={[
                  styles.tick,
                  active && styles.tickActive,
                  {
                    transform: [
                      { rotate: `${(360 / TICK_COUNT) * index}deg` },
                      { translateY: -GUIDE_SIZE / 2 - 10 }
                    ]
                  }
                ]}
              />
            );
          })}
        </View>

        <View style={styles.instructions}>
          {!recording && !uploading ? (
            <View style={[styles.livePill, preflight?.ok ? styles.livePillReady : styles.livePillBad]}>
              <Text style={[styles.livePillText, preflight?.ok && styles.livePillTextReady]}>
                {checkingFrame ? "Checking live frame" : preflight?.ok ? "Live frame accepted" : "Adjust camera"}
              </Text>
            </View>
          ) : null}
          <Text style={styles.instructionTitle}>{instructionTitle}</Text>
          <Text style={styles.instructionCopy}>{instructionCopy}</Text>
          {recording ? (
            <View style={styles.stepBar}>
              <View style={[styles.stepBarFill, { width: `${stepProgress * 100}%` }]} />
            </View>
          ) : null}
        </View>
      </View>

      <ScrollView style={styles.sheet} contentContainerStyle={styles.sheetContent} keyboardShouldPersistTaps="handled">
        <View style={styles.inputGrid}>
          <View style={styles.field}>
            <Text style={styles.fieldLabel}>Student ID</Text>
            <TextInput
              value={studentId}
              onChangeText={setStudentId}
              editable={!recording && !uploading}
              autoCapitalize="none"
              style={styles.input}
              placeholder="student-id"
              placeholderTextColor="rgba(247,243,234,0.38)"
            />
          </View>
          <View style={styles.field}>
            <View style={styles.fieldHeader}>
              <Text style={styles.fieldLabel}>Laptop API</Text>
              <Pressable onPress={useExpoInferredApi} disabled={recording || uploading}>
                <Text style={styles.inlineAction}>Use Expo IP</Text>
              </Pressable>
            </View>
            <TextInput
              value={apiBase}
              onChangeText={setApiBase}
              editable={!recording && !uploading}
              autoCapitalize="none"
              keyboardType="url"
              style={styles.input}
              placeholder="http://10.10.12.154:8000"
              placeholderTextColor="rgba(247,243,234,0.38)"
            />
          </View>
        </View>

        <View style={styles.bucketRow}>
          {CAPTURE_STEPS.map((step) => (
            <View key={step.bucket} style={[styles.bucketChip, recording && activeStep.step.bucket === step.bucket && styles.bucketActive]}>
              <Text style={[styles.bucketText, recording && activeStep.step.bucket === step.bucket && styles.bucketTextActive]}>
                {formatBucket(step.bucket)}
              </Text>
            </View>
          ))}
        </View>

        {error ? <Text style={styles.alertBox}>{error}</Text> : null}

        {session ? (
          <View style={styles.sessionCard}>
            <Text style={styles.sessionTitle}>Session {session.session_id}</Text>
            <Text style={styles.sessionCopy}>
              {session.status} · {Math.round(session.video_bytes / 1024)} KB · {session.accepted_count}/{session.target_count} accepted
            </Text>
          </View>
        ) : null}

        <View style={[styles.preflightCard, preflight?.ok ? styles.preflightReady : styles.preflightBad]}>
          <View>
            <Text style={styles.preflightTitle}>{backendReady ? "Laptop connected" : "Laptop disconnected"}</Text>
            <Text style={styles.preflightCopy}>
              {preflight?.prompt ?? "Waiting for first real frame check from the SmartCampus backend"}
            </Text>
          </View>
          <View style={styles.preflightMetrics}>
            <Text style={styles.metricText}>Q {preflight?.quality_score ?? "--"}</Text>
            <Text style={styles.metricText}>Light {preflight?.metrics.brightness_score ?? "--"}</Text>
            <Text style={styles.metricText}>Blur {preflight?.metrics.blur_score ?? "--"}</Text>
            <Text style={styles.metricText}>Face {preflight?.metrics.face_size ?? "--"}</Text>
          </View>
          <Pressable style={styles.checkButton} onPress={checkCurrentFrame} disabled={checkingFrame || recording || uploading}>
            <Text style={styles.checkButtonText}>{checkingFrame ? "Checking" : "Check now"}</Text>
          </Pressable>
        </View>

        {result ? (
          <View style={[styles.resultCard, result.ok ? styles.resultOk : styles.resultFailed]}>
            <View style={styles.resultMetric}>
              <Text style={styles.resultValue}>{result.accepted_count}/{result.target_count}</Text>
              <Text style={styles.resultLabel}>accepted</Text>
            </View>
            <View style={styles.resultMetric}>
              <Text style={styles.resultValue}>{result.quality_score ?? "--"}</Text>
              <Text style={styles.resultLabel}>quality</Text>
            </View>
            <View style={styles.resultMetric}>
              <Text style={styles.resultValue}>{result.template_embedding_count}</Text>
              <Text style={styles.resultLabel}>templates</Text>
            </View>
            <View style={styles.coverageGrid}>
              {result.coverage.map((bucket) => (
                <Text key={bucket.bucket} style={[styles.coverageChip, bucket.completed && styles.coverageDone]}>
                  {formatBucket(bucket.bucket)} {bucket.accepted}/{bucket.target}
                </Text>
              ))}
            </View>
          </View>
        ) : null}

        <Pressable
          style={[styles.primaryButton, (!permission.granted || uploading || (!recording && (!preflight?.ok || !cameraReady))) && styles.primaryDisabled]}
          disabled={!permission.granted || uploading || (!recording && (!preflight?.ok || !cameraReady))}
          onPress={recording ? finishRecording : startRecording}
        >
          {uploading ? <ActivityIndicator color="#050505" /> : null}
          <Text style={styles.primaryButtonText}>
            {recording ? "Finish capture" : uploading ? "Uploading" : cameraReady ? "Start registration" : "Preparing camera"}
          </Text>
        </Pressable>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  shell: {
    flex: 1,
    backgroundColor: "#050505"
  },
  loadingShell: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#050505"
  },
  permissionShell: {
    flex: 1,
    gap: 18,
    padding: 24,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "#050505"
  },
  permissionTitle: {
    color: "#F7F3EA",
    fontSize: 30,
    fontWeight: "800",
    textAlign: "center"
  },
  permissionCopy: {
    color: "rgba(247,243,234,0.68)",
    fontSize: 16,
    lineHeight: 23,
    textAlign: "center"
  },
  cameraStage: {
    flex: 1,
    minHeight: 500,
    overflow: "hidden",
    backgroundColor: "#000"
  },
  shadowMask: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: "rgba(0,0,0,0.28)"
  },
  topBar: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    zIndex: 4,
    paddingHorizontal: 18,
    paddingTop: 10,
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center"
  },
  cancelText: {
    color: "#70BCFF",
    fontWeight: "700"
  },
  brandText: {
    color: "#EAF8FF",
    fontWeight: "800",
    letterSpacing: 1
  },
  faceGuide: {
    position: "absolute",
    left: "50%",
    top: "45%",
    marginLeft: -GUIDE_SIZE / 2,
    marginTop: -GUIDE_SIZE / 2,
    alignItems: "center",
    justifyContent: "center",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.22)",
    backgroundColor: "rgba(0,0,0,0.08)"
  },
  faceGuideInner: {
    width: "88%",
    height: "88%",
    borderWidth: 1,
    borderStyle: "dashed",
    borderColor: "rgba(255,255,255,0.42)",
    backgroundColor: "rgba(255,255,255,0.02)"
  },
  faceGuideRecording: {
    borderColor: "#6DFF8D",
    borderStyle: "solid"
  },
  tick: {
    position: "absolute",
    left: GUIDE_SIZE / 2 - 1,
    top: GUIDE_SIZE / 2 - 1,
    width: 2,
    height: 13,
    borderRadius: 999,
    backgroundColor: "rgba(255,255,255,0.28)"
  },
  tickActive: {
    backgroundColor: "#6DFF8D"
  },
  instructions: {
    position: "absolute",
    left: 24,
    right: 24,
    bottom: 34,
    zIndex: 4,
    alignItems: "center",
    gap: 8
  },
  instructionTitle: {
    color: "#F7F3EA",
    fontSize: 30,
    fontWeight: "900",
    textAlign: "center"
  },
  instructionCopy: {
    maxWidth: 330,
    color: "rgba(247,243,234,0.84)",
    fontSize: 16,
    lineHeight: 22,
    textAlign: "center"
  },
  stepBar: {
    width: 260,
    height: 6,
    overflow: "hidden",
    borderRadius: 999,
    backgroundColor: "rgba(255,255,255,0.2)"
  },
  stepBarFill: {
    height: "100%",
    borderRadius: 999,
    backgroundColor: "#6DFF8D"
  },
  sheet: {
    maxHeight: 310,
    backgroundColor: "#111"
  },
  sheetContent: {
    gap: 12,
    padding: 16,
    paddingBottom: 26
  },
  inputGrid: {
    gap: 10
  },
  field: {
    gap: 6
  },
  fieldHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    gap: 10,
    alignItems: "center"
  },
  fieldLabel: {
    color: "rgba(247,243,234,0.62)",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1,
    textTransform: "uppercase"
  },
  inlineAction: {
    color: "#70BCFF",
    fontSize: 12,
    fontWeight: "900",
    letterSpacing: 0.6,
    textTransform: "uppercase"
  },
  input: {
    minHeight: 45,
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.12)",
    borderRadius: 12,
    paddingHorizontal: 12,
    color: "#F7F3EA",
    backgroundColor: "rgba(255,255,255,0.06)"
  },
  bucketRow: {
    flexDirection: "row",
    gap: 7,
    flexWrap: "wrap"
  },
  bucketChip: {
    paddingVertical: 8,
    paddingHorizontal: 11,
    borderRadius: 999,
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.12)"
  },
  bucketActive: {
    borderColor: "#6DFF8D",
    backgroundColor: "#6DFF8D"
  },
  bucketText: {
    color: "rgba(247,243,234,0.7)",
    fontSize: 12,
    fontWeight: "800",
    textTransform: "uppercase"
  },
  bucketTextActive: {
    color: "#06120A"
  },
  alertBox: {
    padding: 12,
    borderRadius: 14,
    overflow: "hidden",
    color: "#FFD8CF",
    backgroundColor: "rgba(255,117,91,0.12)",
    borderWidth: 1,
    borderColor: "rgba(255,117,91,0.34)"
  },
  sessionCard: {
    gap: 4,
    padding: 12,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: "rgba(112,188,255,0.28)",
    backgroundColor: "rgba(112,188,255,0.08)"
  },
  sessionTitle: {
    color: "#EAF8FF",
    fontSize: 14,
    fontWeight: "900",
    textTransform: "uppercase"
  },
  sessionCopy: {
    color: "rgba(234,248,255,0.72)",
    fontSize: 13,
    lineHeight: 18
  },
  livePill: {
    paddingVertical: 6,
    paddingHorizontal: 10,
    borderRadius: 999,
    backgroundColor: "rgba(255,117,91,0.18)"
  },
  livePillReady: {
    backgroundColor: "rgba(109,255,141,0.18)"
  },
  livePillBad: {
    backgroundColor: "rgba(255,117,91,0.18)"
  },
  livePillText: {
    color: "#FFD8CF",
    fontSize: 12,
    fontWeight: "900",
    letterSpacing: 0.8,
    textTransform: "uppercase"
  },
  livePillTextReady: {
    color: "#D8FFE0"
  },
  preflightCard: {
    gap: 10,
    padding: 12,
    borderRadius: 14,
    borderWidth: 1
  },
  preflightReady: {
    borderColor: "rgba(109,255,141,0.28)",
    backgroundColor: "rgba(109,255,141,0.08)"
  },
  preflightBad: {
    borderColor: "rgba(255,117,91,0.28)",
    backgroundColor: "rgba(255,117,91,0.08)"
  },
  preflightTitle: {
    color: "#F7F3EA",
    fontSize: 14,
    fontWeight: "900"
  },
  preflightCopy: {
    color: "rgba(247,243,234,0.72)",
    fontSize: 13,
    lineHeight: 18
  },
  preflightMetrics: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 6
  },
  metricText: {
    overflow: "hidden",
    paddingVertical: 5,
    paddingHorizontal: 8,
    borderRadius: 999,
    color: "rgba(247,243,234,0.78)",
    backgroundColor: "rgba(255,255,255,0.08)",
    fontSize: 12,
    fontWeight: "800"
  },
  checkButton: {
    alignSelf: "flex-start",
    paddingVertical: 8,
    paddingHorizontal: 12,
    borderRadius: 999,
    backgroundColor: "rgba(247,243,234,0.12)"
  },
  checkButtonText: {
    color: "#F7F3EA",
    fontWeight: "900",
    textTransform: "uppercase",
    fontSize: 12
  },
  resultCard: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 10,
    padding: 12,
    borderRadius: 16,
    borderWidth: 1
  },
  resultOk: {
    borderColor: "rgba(109,255,141,0.28)",
    backgroundColor: "rgba(109,255,141,0.08)"
  },
  resultFailed: {
    borderColor: "rgba(255,117,91,0.28)",
    backgroundColor: "rgba(255,117,91,0.08)"
  },
  resultMetric: {
    flex: 1,
    minWidth: 80
  },
  resultValue: {
    color: "#F7F3EA",
    fontSize: 20,
    fontWeight: "900"
  },
  resultLabel: {
    color: "rgba(247,243,234,0.64)",
    fontSize: 12,
    textTransform: "uppercase"
  },
  coverageGrid: {
    width: "100%",
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 7
  },
  coverageChip: {
    color: "rgba(247,243,234,0.66)",
    paddingVertical: 5,
    paddingHorizontal: 8,
    borderRadius: 999,
    overflow: "hidden",
    backgroundColor: "rgba(255,255,255,0.06)"
  },
  coverageDone: {
    color: "#06120A",
    backgroundColor: "#6DFF8D"
  },
  primaryButton: {
    minHeight: 54,
    borderRadius: 999,
    alignItems: "center",
    justifyContent: "center",
    flexDirection: "row",
    gap: 8,
    backgroundColor: "#F7F3EA"
  },
  primaryDisabled: {
    opacity: 0.55
  },
  primaryButtonText: {
    color: "#050505",
    fontWeight: "900",
    letterSpacing: 1.2,
    textTransform: "uppercase"
  }
});
