import { CameraView, useCameraPermissions } from "expo-camera";
import { StatusBar } from "expo-status-bar";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Dimensions,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  SafeAreaView,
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

const CAPTURE_STEPS: CaptureStep[] = [
  { bucket: "frontal", title: "Center your face", instruction: "Look forward and hold steady", durationMs: 2600 },
  { bucket: "left", title: "Turn left", instruction: "Move your head slowly to the left", durationMs: 2600 },
  { bucket: "right", title: "Turn right", instruction: "Move your head slowly to the right", durationMs: 2600 },
  { bucket: "vertical", title: "Tilt slightly", instruction: "Tilt up or down, then hold", durationMs: 1900 },
  { bucket: "depth", title: "Change distance", instruction: "Move a little closer or farther", durationMs: 1900 }
];

const DEFAULT_API_BASE = process.env.EXPO_PUBLIC_API_BASE ?? "http://10.10.12.154:8000";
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
  const startedAtRef = useRef<number | null>(null);
  const timelineRef = useRef(buildTimeline());

  const [permission, requestPermission] = useCameraPermissions();
  const [studentId, setStudentId] = useState("demo-student");
  const [apiBase, setApiBase] = useState(DEFAULT_API_BASE);
  const [recording, setRecording] = useState(false);
  const [uploading, setUploading] = useState(false);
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

  function stopTimer() {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  function startTimer() {
    stopTimer();
    timerRef.current = setInterval(() => {
      if (startedAtRef.current === null) return;
      const nextElapsed = Date.now() - startedAtRef.current;
      setElapsedMs(nextElapsed);
      if (nextElapsed >= totalDurationMs + 350) {
        void stopRecording();
      }
    }, 80);
  }

  async function startRecording() {
    if (!cameraRef.current || recording || uploading) return;
    setResult(null);
    setError(null);
    setElapsedMs(0);
    timelineRef.current = buildTimeline();
    startedAtRef.current = Date.now();
    setRecording(true);
    startTimer();

    try {
      const video = await cameraRef.current.recordAsync({
        maxDuration: Math.ceil((totalDurationMs + 800) / 1000)
      });
      stopTimer();
      setRecording(false);
      if (video?.uri) {
        await uploadVideo(video.uri);
      }
    } catch (exc) {
      stopTimer();
      setRecording(false);
      const message = exc instanceof Error ? exc.message : "Recording failed";
      setError(message);
    }
  }

  async function stopRecording() {
    if (!recording) return;
    cameraRef.current?.stopRecording();
    stopTimer();
  }

  async function uploadVideo(uri: string) {
    setUploading(true);
    setError(null);
    const trimmedId = studentId.trim() || "demo-student";
    const form = new FormData();
    form.append("label", trimmedId);
    form.append("challenge_timeline_json", JSON.stringify(timelineRef.current));
    form.append("video", {
      uri,
      name: `${trimmedId}-enrollment.mp4`,
      type: "video/mp4"
    } as unknown as Blob);

    try {
      const response = await fetch(`${apiBase.replace(/\/$/, "")}/api/student-enrollment/video`, {
        method: "POST",
        body: form
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail ?? "Server rejected enrollment");
      }
      setResult(payload as EnrollmentResult);
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : "Upload failed";
      setError(message);
    } finally {
      setUploading(false);
    }
  }

  if (!permission) {
    return (
      <SafeAreaView style={styles.loadingShell}>
        <ActivityIndicator color="#6DFF8D" />
      </SafeAreaView>
    );
  }

  if (!permission.granted) {
    return (
      <SafeAreaView style={styles.permissionShell}>
        <StatusBar style="light" />
        <Text style={styles.permissionTitle}>Camera access required</Text>
        <Text style={styles.permissionCopy}>SmartCampus ID needs the front camera to record your guided enrollment clip.</Text>
        <Pressable style={styles.primaryButton} onPress={requestPermission}>
          <Text style={styles.primaryButtonText}>Allow camera</Text>
        </Pressable>
      </SafeAreaView>
    );
  }

  const instructionTitle = uploading
    ? "Verifying enrollment"
    : result
      ? result.ok
        ? "Enrollment complete"
        : "Try again"
      : activeStep.step.title;
  const instructionCopy = uploading
    ? "Your laptop is checking pose, liveness, and AdaFace templates"
    : result
      ? result.ok
        ? `${result.saved_embedding_count} templates saved for ${result.registered_label}`
        : result.latest_rejection_reason ?? "The server could not collect enough accepted samples"
      : activeStep.step.instruction;

  return (
    <KeyboardAvoidingView style={styles.shell} behavior={Platform.OS === "ios" ? "padding" : undefined}>
      <StatusBar style="light" />
      <View style={styles.cameraStage}>
        <CameraView ref={cameraRef} style={StyleSheet.absoluteFill} facing="front" mode="video" />
        <View style={styles.shadowMask} />
        <SafeAreaView style={styles.topBar}>
          <Pressable onPress={() => Alert.alert("Cancel enrollment", "Close Expo Go or restart the capture when ready.")}>
            <Text style={styles.cancelText}>Cancel</Text>
          </Pressable>
          <Text style={styles.brandText}>SmartCampus ID</Text>
        </SafeAreaView>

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
            <Text style={styles.fieldLabel}>Laptop API</Text>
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
          style={[styles.primaryButton, (!permission.granted || uploading) && styles.primaryDisabled]}
          disabled={!permission.granted || uploading}
          onPress={recording ? stopRecording : startRecording}
        >
          {uploading ? <ActivityIndicator color="#050505" /> : null}
          <Text style={styles.primaryButtonText}>
            {recording ? "Finish capture" : uploading ? "Uploading" : "Start registration"}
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
  fieldLabel: {
    color: "rgba(247,243,234,0.62)",
    fontSize: 12,
    fontWeight: "800",
    letterSpacing: 1,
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
