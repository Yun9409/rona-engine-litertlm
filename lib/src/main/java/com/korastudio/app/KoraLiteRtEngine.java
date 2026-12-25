package com.korastudio.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Build;
import android.util.Base64;

import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.Contents;
import com.google.ai.edge.litertlm.Conversation;
import com.google.ai.edge.litertlm.ConversationConfig;
import com.google.ai.edge.litertlm.Engine;
import com.google.ai.edge.litertlm.EngineConfig;
import com.google.ai.edge.litertlm.Message;
import com.google.ai.edge.litertlm.SamplerConfig;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * Embedded Google AI Edge LiteRT-LM runtime and local OpenAI-compatible HTTP bridge.
 * Decoupled from Capacitor via HostBridge callbacks.
 */
public final class KoraLiteRtEngine {
    public interface HostBridge {
        Context getContext();
        ExecutorService getIoExecutor();
        void ensureAllLocalEnginesUnloaded(String reason);
        long getAvailableRamBytes();
        void sweepBackgroundAppsIfAllowed();
        String getOrCreateLocalLlmApiToken();
        boolean isAllowedLocalHttpHostHeader(String hostHeader);
        void emitLiteRtDelta(String requestId, String delta);
        void emitLiteRtReplace(String requestId, String text);
    }

    public static final class LoadResult {
        public final String modelName;
        public final String modelPath;
        public final String backend;
        public final int maxTokens;
        public final int requestedMaxTokens;
        public final boolean contextFallbackApplied;
        public final String contextFallbackReason;
        public final boolean hasVision;
        public final boolean speculativeDecoding;
        public final boolean httpBridgeActive;
        public final String baseUrl;
        public final String localApiToken;
        public final String httpBridgeError;
        public final String fallbackNote;

        public LoadResult(
            String modelName,
            String modelPath,
            String backend,
            int maxTokens,
            int requestedMaxTokens,
            boolean contextFallbackApplied,
            String contextFallbackReason,
            boolean hasVision,
            boolean speculativeDecoding,
            boolean httpBridgeActive,
            String baseUrl,
            String localApiToken,
            String httpBridgeError,
            String fallbackNote
        ) {
            this.modelName = modelName;
            this.modelPath = modelPath;
            this.backend = backend;
            this.maxTokens = maxTokens;
            this.requestedMaxTokens = requestedMaxTokens;
            this.contextFallbackApplied = contextFallbackApplied;
            this.contextFallbackReason = contextFallbackReason;
            this.hasVision = hasVision;
            this.speculativeDecoding = speculativeDecoding;
            this.httpBridgeActive = httpBridgeActive;
            this.baseUrl = baseUrl;
            this.localApiToken = localApiToken;
            this.httpBridgeError = httpBridgeError;
            this.fallbackNote = fallbackNote;
        }
    }

    public static final class ChatResult {
        public final String text;
        public final String model;
        public final String backend;

        public ChatResult(String text, String model, String backend) {
            this.text = text;
            this.model = model;
            this.backend = backend;
        }
    }

    private final HostBridge host;

    private static String sha256HexBytes(byte[] data) {
        if (data == null) return "";
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] dig = md.digest(data);
            StringBuilder sb = new StringBuilder(dig.length * 2);
            for (byte b : dig) {
                sb.append(String.format(Locale.US, "%02x", b & 0xFF));
            }
            return sb.toString();
        } catch (Throwable ignored) {
            return "";
        }
    }

    private static String resolveSafeLocalCorsOrigin(String rawOrigin) {
        if (rawOrigin == null) return null;
        if (rawOrigin.indexOf('\r') >= 0 || rawOrigin.indexOf('\n') >= 0) return null;
        String trimmed = rawOrigin.trim();
        if (trimmed.isEmpty()) return null;
        if ("capacitor://localhost".equalsIgnoreCase(trimmed)) {
            return "capacitor://localhost";
        }
        try {
            URL u = new URL(trimmed);
            String scheme = u.getProtocol() != null ? u.getProtocol().toLowerCase(Locale.ROOT) : "";
            String hostName = u.getHost() != null ? u.getHost().toLowerCase(Locale.ROOT) : "";
            if (("http".equals(scheme) || "https".equals(scheme))
                && ("localhost".equals(hostName) || "127.0.0.1".equals(hostName))) {
                int port = u.getPort();
                return scheme + "://" + hostName + (port > 0 ? ":" + port : "");
            }
        } catch (Exception ignored) {
            // Invalid URL
        }
        return null;
    }
    private final Object liteRtLock = new Object();
    private volatile Engine liteRtEngine = null;
    private volatile Conversation activeLiteRtConversation = null;
    private volatile String liteRtLoadedModel = "";
    private volatile String liteRtLoadedPath = "";
    private volatile String liteRtActiveBackend = "";
    private volatile int liteRtLoadedMaxTokens = 0;
    private volatile int liteRtRequestedMaxTokens = 0;
    private volatile boolean liteRtContextFallbackApplied = false;
    private volatile String liteRtContextFallbackReason = "";
    private volatile boolean liteRtHasVision = false;
    private volatile boolean liteRtSpeculativeEnabled = false;
    private volatile boolean liteRtCancelRequested = false;
    private volatile boolean lastLiteRtRepetitionAborted = false;
    private volatile boolean lastLiteRtUtf8Corrupted = false;
    private Conversation cachedLiteRtConversation = null;
    private Engine cachedLiteRtEngineRef = null;
    private String cachedLiteRtSystemPrompt = null;
    private String cachedLiteRtSamplerKey = null;
    private List<String> cachedLiteRtTranscript = null;
    private String cachedLiteRtLastAltAssistantFp = null;
    private String cachedLiteRtLastAltUserFp = null;
    private static final java.util.regex.Pattern LITERT_TURN_CONTEXT_RE =
        java.util.regex.Pattern.compile("(?s)^\\s*<turn_context>.*?</turn_context>\\s*");
    private volatile Class<?> cachedLiteRtCallbackCls = null;
    private volatile Class<?> cachedLiteRtConvCls = null;
    private volatile Method cachedLiteRtSendAsyncStr = null;
    private volatile Method cachedLiteRtSendAsyncMsg = null;
    private volatile Method cachedLiteRtSendAsyncContents = null;
    private volatile Method cachedLiteRtSendAsyncStrRep = null;
    private volatile Method cachedLiteRtSendAsyncMsgRep = null;
    private volatile Method cachedLiteRtSendAsyncContentsRep = null;
    private volatile ServerSocket liteRtHttpServer = null;
    private volatile int liteRtHttpPort = 8080;

    public KoraLiteRtEngine(HostBridge host) {
        this.host = host;
    }

    public boolean isLoaded() { return liteRtEngine != null; }
    public boolean hasActiveConversation() { return activeLiteRtConversation != null; }
    public String getLoadedModel() { return liteRtLoadedModel; }
    public String getLoadedPath() { return liteRtLoadedPath; }
    public String getActiveBackend() { return liteRtActiveBackend; }
    public int getLoadedMaxTokens() { return liteRtLoadedMaxTokens; }
    public int getRequestedMaxTokens() { return liteRtRequestedMaxTokens; }
    public boolean isContextFallbackApplied() { return liteRtContextFallbackApplied; }
    public String getContextFallbackReason() { return liteRtContextFallbackReason; }
    public boolean hasVision() { return liteRtHasVision; }
    public boolean isSpeculativeEnabled() { return liteRtSpeculativeEnabled; }

    public LoadResult loadModel(
        File modelFile,
        String preferredBackend,
        int maxTokens,
        int threads,
        boolean enableVision,
        boolean enableSpeculative
    ) throws Throwable {
        synchronized (liteRtLock) {
            try {
                        host.ensureAllLocalEnginesUnloaded("loadLiteRtModel");

                        long modelBytes = modelFile.length();
                        long availRamBytes = host.getAvailableRamBytes();
                        if (shouldSweepRamBeforeLiteRtLoad(modelBytes, availRamBytes)) {
                            host.sweepBackgroundAppsIfAllowed();
                            System.gc();
                            availRamBytes = host.getAvailableRamBytes();
                        }

                        File cacheDir = new File(host.getContext().getCacheDir(), "litert_cache");
                        if (!cacheDir.exists()) cacheDir.mkdirs();

                        // Free-RAM-headroom-aware maxNumTokens up to 65,536 with automatic stepwise OOM fallback.
                        // Gemma 4 / ring2048 sliding-window checkpoints use far less KV-cache RAM than uniform-attention models.
                        final int requestedTokens = Math.max(1024, Math.min(65536, maxTokens));
                        int initialTokens = requestedTokens;
                        String lowerModelName = modelFile.getName().toLowerCase(Locale.ROOT);
                        boolean isRingOrGemma4 = lowerModelName.contains("ring")
                            || lowerModelName.contains("gemma-4")
                            || lowerModelName.contains("gemma4")
                            || lowerModelName.contains("swa");
                        if (availRamBytes > 0L && modelBytes > 0L) {
                            long freeAfterModel = availRamBytes - modelBytes;
                            final long MB = 1024L * 1024L;
                            final long GB = 1024L * MB;
                            if (isRingOrGemma4) {
                                if (freeAfterModel < 450L * MB) {
                                    initialTokens = Math.min(initialTokens, 4096);
                                } else if (freeAfterModel < 900L * MB) {
                                    initialTokens = Math.min(initialTokens, 16384);
                                } else if (freeAfterModel < 1400L * MB) {
                                    initialTokens = Math.min(initialTokens, 32768);
                                }
                            } else {
                                if (freeAfterModel < 600L * MB) {
                                    initialTokens = Math.min(initialTokens, 2048);
                                } else if (freeAfterModel < 1024L * MB) {
                                    initialTokens = Math.min(initialTokens, 4096);
                                } else if (freeAfterModel < 1638L * MB) {
                                    initialTokens = Math.min(initialTokens, 8192);
                                } else if (freeAfterModel < 2252L * MB) {
                                    initialTokens = Math.min(initialTokens, 16384);
                                } else if (freeAfterModel < 3L * GB) {
                                    initialTokens = Math.min(initialTokens, 32768);
                                }
                            }
                        }

                        boolean wantNpu = "npu".equalsIgnoreCase(preferredBackend);
                        boolean wantGpu = !"cpu".equalsIgnoreCase(preferredBackend);
                        Engine loaded = null;
                        int loadedMaxTokens = initialTokens;
                        boolean loadedHasVision = false;
                        boolean loadedSpeculative = false;
                        boolean fixedContextFallbackTriggered = false;
                        int probedMaxCtx = probeLiteRtModelMaxContext(modelFile.getAbsolutePath());
                        if (probedMaxCtx > 0 && probedMaxCtx < initialTokens) {
                            if (probedMaxCtx == 4096 && requestedTokens > 4096) {
                                fixedContextFallbackTriggered = true;
                            }
                            initialTokens = probedMaxCtx;
                            loadedMaxTokens = initialTokens;
                        }
                        String actualBackend = wantNpu ? "NPU" : (wantGpu ? "GPU" : "CPU");
                        String gpuError = null;
                        String npuNote = null;
                        final int VISION_NONE = 0;
                        final int VISION_CPU = 1;
                        final int VISION_GPU = 2;
                        // Prioritize CPU vision backend alongside GPU LLM (matching validated Gemma 4 64K + MTP + Vision config).
                        int[] gpuVisionModes = enableVision
                            ? new int[] { VISION_CPU, VISION_GPU, VISION_NONE }
                            : new int[] { VISION_NONE };
                        boolean[] cpuVisionAttempts = enableVision ? new boolean[] { true, false } : new boolean[] { false };
                        int visionThreads = Math.max(1, threads);
                        boolean[] specPrefAttempts = enableSpeculative ? new boolean[] { true, false } : new boolean[] { false };

                        if (wantNpu) {
                            String npuDispatchDir = findLiteRtNpuDispatchDir();
                            if (npuDispatchDir == null) {
                                npuNote = "NPU 디스패치 라이브러리(libLiteRtDispatch_*.so) 미설치로 GPU로 자동 전환됨";
                            } else {
                                Backend npuProbe = createLiteRtNpuBackend(npuDispatchDir);
                                if (npuProbe == null) {
                                    npuNote = "현재 LiteRT-LM SDK가 Backend.NPU를 지원하지 않아 GPU로 자동 전환됨";
                                } else {
                                    closeBackendQuietly(npuProbe);
                                    npuProbe = null;
                                    int[] npuLadder = buildLiteRtTokenLadder(initialTokens, Math.min(initialTokens, 2048));
                                    Backend npuVisionCandidate = enableVision ? createLiteRtNpuBackend(npuDispatchDir) : null;
                                    Backend adoptedNpuBackend = null;
                                    Backend adoptedVisionBackend = null;
                                    List<Backend> npuVisionList = new ArrayList<>();
                                    try {
                                        if (enableVision && npuVisionCandidate != null) {
                                            npuVisionList.add(npuVisionCandidate);
                                        }
                                        if (enableVision) {
                                            npuVisionList.add(new Backend.CPU(visionThreads, null));
                                        }
                                        npuVisionList.add(null);
                                        for (int idx = 0; idx < npuLadder.length; idx++) {
                                            int tryTokens = npuLadder[idx];
                                            boolean jumpTo4096 = false;
                                            for (Backend visionBackend : npuVisionList) {
                                                Backend npuBackend = createLiteRtNpuBackend(npuDispatchDir);
                                                if (npuBackend == null) {
                                                    npuNote = "현재 LiteRT-LM SDK가 Backend.NPU를 지원하지 않아 GPU로 자동 전환됨";
                                                    break;
                                                }
                                                try {
                                                    for (boolean trySpec : specPrefAttempts) {
                                                        boolean specApplied = false;
                                                        Object specCfg = null;
                                                        if (trySpec) {
                                                            specCfg = buildLiteRtSpeculativeConfig(true);
                                                            boolean flagApplied = setLiteRtSpeculativeDecoding(true);
                                                            specApplied = (specCfg != null) || flagApplied;
                                                            if (!specApplied) continue;
                                                        } else {
                                                            setLiteRtSpeculativeDecoding(false);
                                                            specCfg = buildLiteRtSpeculativeConfig(false);
                                                        }
                                                        Engine npuEngine = null;
                                                        try {
                                                            EngineConfig npuCfg = createLiteRtEngineConfig(
                                                                modelFile.getAbsolutePath(),
                                                                npuBackend,
                                                                visionBackend,
                                                                tryTokens,
                                                                cacheDir.getAbsolutePath(),
                                                                specCfg
                                                            );
                                                            npuEngine = new Engine(npuCfg);
                                                            npuEngine.initialize();
                                                            loaded = npuEngine;
                                                            adoptedNpuBackend = npuBackend;
                                                            adoptedVisionBackend = visionBackend;
                                                            loadedMaxTokens = tryTokens;
                                                            loadedHasVision = (visionBackend != null);
                                                            loadedSpeculative = specApplied;
                                                            StringBuilder label = new StringBuilder("NPU");
                                                            if (loadedHasVision) label.append(" + 비전");
                                                            if (specApplied) label.append(" · MTP");
                                                            if (tryTokens < requestedTokens) label.append(" (").append(tryTokens).append("ctx 자동조정)");
                                                            actualBackend = label.toString();
                                                            break;
                                                        } catch (Throwable npuEx) {
                                                            npuNote = npuEx.getMessage() != null ? npuEx.getMessage() : npuEx.getClass().getSimpleName();
                                                            if (npuEngine != null) {
                                                                try { npuEngine.close(); } catch (Throwable ignored) {}
                                                            }
                                                            setLiteRtSpeculativeDecoding(false);
                                                            System.runFinalization();
                                                            System.gc();
                                                            try { Thread.sleep(200L); } catch (InterruptedException ie) { Thread.currentThread().interrupt(); }
                                                            if (tryTokens > 4096 && isLiteRtFixedContextError(npuEx)) {
                                                                fixedContextFallbackTriggered = true;
                                                                jumpTo4096 = true;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                } finally {
                                                    if (npuBackend != null && npuBackend != adoptedNpuBackend) {
                                                        closeBackendQuietly(npuBackend);
                                                        npuBackend = null;
                                                    }
                                                }
                                                if (loaded != null || jumpTo4096 || npuNote != null && npuNote.contains("지원하지 않아")) break;
                                            }
                                            if (loaded != null || (npuNote != null && npuNote.contains("지원하지 않아"))) break;
                                            if (jumpTo4096) {
                                                for (int k = idx + 1; k < npuLadder.length; k++) {
                                                    if (npuLadder[k] == 4096) {
                                                        idx = k - 1;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                    } finally {
                                        if (npuVisionCandidate != null && npuVisionCandidate != adoptedVisionBackend) {
                                            closeBackendQuietly(npuVisionCandidate);
                                        }
                                        npuVisionCandidate = null;
                                        npuVisionList.clear();
                                    }
                                }
                            }
                        }

                        if (loaded == null && wantGpu) {
                            int[] gpuLadder = buildLiteRtTokenLadder(initialTokens, Math.min(initialTokens, 2048));
                            for (int idx = 0; idx < gpuLadder.length; idx++) {
                                int tryTokens = gpuLadder[idx];
                                boolean jumpTo4096 = false;
                                for (int visionMode : gpuVisionModes) {
                                    Backend visionBackend = null;
                                    if (visionMode == VISION_CPU) {
                                        visionBackend = new Backend.CPU(visionThreads, null);
                                    } else if (visionMode == VISION_GPU) {
                                        visionBackend = new Backend.GPU();
                                    }
                                    boolean[] specAttempts = specPrefAttempts;
                                    for (boolean trySpec : specAttempts) {
                                        boolean specApplied = false;
                                        Object specCfg = null;
                                        if (trySpec) {
                                            specCfg = buildLiteRtSpeculativeConfig(true);
                                            boolean flagApplied = setLiteRtSpeculativeDecoding(true);
                                            specApplied = (specCfg != null) || flagApplied;
                                            if (!specApplied) {
                                                // SpeculativeDecodingConfig / ExperimentalFlags not exposed in this SDK build; fall through to standard load once.
                                                continue;
                                            }
                                        } else {
                                            setLiteRtSpeculativeDecoding(false);
                                            specCfg = buildLiteRtSpeculativeConfig(false);
                                        }
                                        Engine gpuEngine = null;
                                        try {
                                            EngineConfig gpuCfg = createLiteRtEngineConfig(
                                                modelFile.getAbsolutePath(),
                                                new Backend.GPU(),
                                                visionBackend,
                                                tryTokens,
                                                cacheDir.getAbsolutePath(),
                                                specCfg
                                            );
                                            gpuEngine = new Engine(gpuCfg);
                                            gpuEngine.initialize();
                                            loaded = gpuEngine;
                                            loadedMaxTokens = tryTokens;
                                            loadedHasVision = (visionMode != VISION_NONE);
                                            loadedSpeculative = specApplied;
                                            StringBuilder label = new StringBuilder("GPU");
                                            if (visionMode == VISION_CPU) label.append(" + CPU비전");
                                            else if (visionMode == VISION_GPU) label.append(" + GPU비전");
                                            if (specApplied) label.append(" · MTP");
                                            if (tryTokens < requestedTokens) label.append(" (").append(tryTokens).append("ctx 자동조정)");
                                            actualBackend = label.toString();
                                            break;
                                        } catch (Throwable gpuEx) {
                                            gpuError = gpuEx.getMessage() != null ? gpuEx.getMessage() : gpuEx.getClass().getSimpleName();
                                            // CRITICAL: Always close partially initialized GPU engine to prevent native OpenCL/Vulkan buffer leak!
                                            if (gpuEngine != null) {
                                                try { gpuEngine.close(); } catch (Throwable ignored) {}
                                            }
                                            setLiteRtSpeculativeDecoding(false);
                                            System.runFinalization();
                                            System.gc();
                                            try { Thread.sleep(200L); } catch (InterruptedException ie) { Thread.currentThread().interrupt(); }
                                            if (tryTokens > 4096 && isLiteRtFixedContextError(gpuEx)) {
                                                fixedContextFallbackTriggered = true;
                                                jumpTo4096 = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (loaded != null || jumpTo4096) break;
                                }
                                if (loaded != null) break;
                                if (jumpTo4096) {
                                    for (int k = idx + 1; k < gpuLadder.length; k++) {
                                        if (gpuLadder[k] == 4096) {
                                            idx = k - 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        if (loaded == null) {
                            setLiteRtSpeculativeDecoding(false);
                            int cpuStart = wantGpu ? Math.min(initialTokens, 16384) : initialTokens;
                            int[] cpuLadder = buildLiteRtTokenLadder(cpuStart, 1024);
                            Throwable lastCpuEx = null;
                            for (int idx = 0; idx < cpuLadder.length; idx++) {
                                int tryTokens = cpuLadder[idx];
                                boolean jumpTo4096 = false;
                                int tryThreads = (tryTokens <= 2048 && idx > 0)
                                    ? Math.max(1, Math.min(4, threads))
                                    : Math.max(1, threads);
                                for (boolean tryVision : cpuVisionAttempts) {
                                    Engine cpuEngine = null;
                                    try {
                                        EngineConfig cpuCfg = createLiteRtEngineConfig(
                                            modelFile.getAbsolutePath(),
                                            new Backend.CPU(tryThreads, null),
                                            tryVision ? new Backend.CPU(tryThreads, null) : null,
                                            tryTokens,
                                            cacheDir.getAbsolutePath(),
                                            buildLiteRtSpeculativeConfig(false)
                                        );
                                        cpuEngine = new Engine(cpuCfg);
                                        cpuEngine.initialize();
                                        loaded = cpuEngine;
                                        loadedMaxTokens = tryTokens;
                                        loadedHasVision = tryVision;
                                        loadedSpeculative = false;
                                        actualBackend = wantGpu
                                            ? ("CPU (GPU 폴백 · " + tryTokens + "ctx)")
                                            : (tryTokens < requestedTokens ? ("CPU (" + tryTokens + "ctx 자동조정)") : "CPU");
                                        break;
                                    } catch (Throwable cpuEx) {
                                        lastCpuEx = cpuEx;
                                        if (cpuEngine != null) {
                                            try { cpuEngine.close(); } catch (Throwable ignored) {}
                                        }
                                        System.runFinalization();
                                        System.gc();
                                        try { Thread.sleep(200L); } catch (InterruptedException ie) { Thread.currentThread().interrupt(); }
                                        if (tryTokens > 4096 && isLiteRtFixedContextError(cpuEx)) {
                                            fixedContextFallbackTriggered = true;
                                            jumpTo4096 = true;
                                            break;
                                        }
                                    }
                                }
                                if (loaded != null) break;
                                if (jumpTo4096) {
                                    for (int k = idx + 1; k < cpuLadder.length; k++) {
                                        if (cpuLadder[k] == 4096) {
                                            idx = k - 1;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (loaded == null && lastCpuEx != null) {
                                throw lastCpuEx;
                            }
                        }

                        boolean contextFallbackApplied = loadedMaxTokens < requestedTokens;
                        String contextFallbackReason = "";
                        if (contextFallbackApplied) {
                            if (fixedContextFallbackTriggered && loadedMaxTokens == 4096) {
                                contextFallbackReason = "이 .litertlm 모델 파일이 4096 컨텍스트로 고정되어 있어 4096 토큰으로 자동 폴백 로드되었습니다.";
                            } else {
                                contextFallbackReason = "기기 가용 RAM 또는 모델 제한으로 인해 요청 " + requestedTokens + " → " + loadedMaxTokens + " 토큰으로 자동 조정되었습니다.";
                            }
                        }

                        liteRtEngine = loaded;
                        liteRtLoadedModel = modelFile.getName();
                        liteRtLoadedPath = modelFile.getAbsolutePath();
                        liteRtActiveBackend = actualBackend;
                        liteRtLoadedMaxTokens = loadedMaxTokens;
                        liteRtRequestedMaxTokens = requestedTokens;
                        liteRtContextFallbackApplied = contextFallbackApplied;
                        liteRtContextFallbackReason = contextFallbackReason;
                        liteRtHasVision = loadedHasVision;
                        liteRtSpeculativeEnabled = loadedSpeculative;

                        // Expose OpenAI-compatible local endpoint at 127.0.0.1:8080/v1 so embedded official RisuAI can use LiteRT-LM directly!
                        boolean httpBridgeOk = startLiteRtHttpBridge(8080);
                String combinedFallback = (gpuError != null && npuNote != null)
                    ? (npuNote + " | " + gpuError)
                    : (gpuError != null ? gpuError : npuNote);
                return new LoadResult(
                    liteRtLoadedModel,
                    liteRtLoadedPath,
                    actualBackend,
                    loadedMaxTokens,
                    requestedTokens,
                    contextFallbackApplied,
                    contextFallbackReason,
                    loadedHasVision,
                    loadedSpeculative,
                    httpBridgeOk,
                    httpBridgeOk ? ("http://127.0.0.1:" + liteRtHttpPort + "/v1") : "",
                    host.getOrCreateLocalLlmApiToken(),
                    httpBridgeOk ? null : "LiteRT 로컬 HTTP 브릿지(포트 8080) 바인딩에 실패했습니다.",
                    combinedFallback
                );
            } catch (Throwable e) {
                unload();
                throw e;
            }
        }
    }

    public ChatResult chat(
        String systemInstruction,
        JSONArray messagesArr,
        double temperature,
        double topP,
        int topK,
        int seed,
        double repeatPenalty,
        double presencePenalty,
        double frequencyPenalty,
        int repeatPenaltyRange,
        String requestId
    ) throws Throwable {
        synchronized (liteRtLock) {
            Engine eng = liteRtEngine;
            if (eng == null || !eng.isInitialized()) {
                throw new IllegalStateException("로드된 LiteRT-LM 모델이 없습니다. 먼저 .litertlm 모델을 선택해 실행하세요.");
            }
            String replyText = executeLiteRtChatLocked(
                eng,
                systemInstruction,
                messagesArr,
                temperature,
                topP,
                topK,
                seed,
                repeatPenalty,
                presencePenalty,
                frequencyPenalty,
                repeatPenaltyRange,
                requestId
            );
            return new ChatResult(replyText, liteRtLoadedModel, liteRtActiveBackend);
        }
    }

    public void cancelChat() {
        liteRtCancelRequested = true;
        Conversation conv = activeLiteRtConversation;
        if (conv != null) {
            try {
                conv.cancelProcess();
            } catch (Throwable ignored) {}
        }
    }

    private static int[] buildLiteRtTokenLadder(int startTokens, int floorTokens) {
        int[] presets = new int[] { 65536, 32768, 16384, 8192, 4096, 2048, 1024 };
        java.util.ArrayList<Integer> list = new java.util.ArrayList<>();
        int clampedStart = Math.max(floorTokens, Math.min(65536, startTokens));
        list.add(clampedStart);
        for (int p : presets) {
            if (p < clampedStart && p >= floorTokens) {
                list.add(p);
            }
        }
        int[] out = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            out[i] = list.get(i);
        }
        return out;
    }

    private static boolean setLiteRtSpeculativeDecoding(boolean enabled) {
        boolean applied = false;
        try {
            Class<?> expCls = Class.forName("com.google.ai.edge.litertlm.ExperimentalFlags");
            Object target = null;
            try {
                Field instField = expCls.getField("INSTANCE");
                instField.setAccessible(true);
                target = instField.get(null);
            } catch (Throwable ignored) {}
            // LiteRT-LM 0.20+ uses boxed Boolean (java.lang.Boolean); 0.19.x used primitive boolean.
            try {
                Method setter = expCls.getMethod("setEnableSpeculativeDecoding", Boolean.class);
                setter.setAccessible(true);
                setter.invoke(target, Boolean.valueOf(enabled));
                applied = true;
            } catch (Throwable ignored) {}
            if (!applied) {
                try {
                    Method setter = expCls.getMethod("setEnableSpeculativeDecoding", boolean.class);
                    setter.setAccessible(true);
                    setter.invoke(target, enabled);
                    applied = true;
                } catch (Throwable ignored) {}
            }
            if (!applied) {
                try {
                    Field flagField = expCls.getDeclaredField("enableSpeculativeDecoding");
                    flagField.setAccessible(true);
                    if (flagField.getType() == boolean.class) {
                        flagField.setBoolean(target, enabled);
                    } else {
                        flagField.set(target, Boolean.valueOf(enabled));
                    }
                    applied = true;
                } catch (Throwable ignored) {}
            }
        } catch (Throwable ignored) {}
        return applied;
    }

    /**
     * Builds LiteRT-LM 0.20+ SpeculativeDecodingConfig(SpeculativeDecodingMode.ADAPTIVE / ON / OFF)
     * via reflection so older SDK builds continue working cleanly.
     */
    private static Object buildLiteRtSpeculativeConfig(boolean enabled) {
        try {
            Class<?> modeCls = Class.forName("com.google.ai.edge.litertlm.SpeculativeDecodingMode");
            Class<?> cfgCls = Class.forName("com.google.ai.edge.litertlm.SpeculativeDecodingConfig");
            Object modeVal = null;
            if (enabled) {
                try {
                    modeVal = modeCls.getField("ADAPTIVE").get(null);
                } catch (Throwable ignored) {}
                if (modeVal == null) {
                    try {
                        modeVal = modeCls.getField("ON").get(null);
                    } catch (Throwable ignored) {}
                }
            } else {
                try {
                    modeVal = modeCls.getField("OFF").get(null);
                } catch (Throwable ignored) {}
            }
            if (modeVal == null) return null;
            try {
                Constructor<?> ctor = cfgCls.getConstructor(modeCls);
                return ctor.newInstance(modeVal);
            } catch (Throwable ignored) {}
            try {
                Constructor<?> ctor = cfgCls.getConstructor(modeCls, Float.class);
                return ctor.newInstance(modeVal, null);
            } catch (Throwable ignored) {}
        } catch (Throwable ignored) {}
        return null;
    }

    /**
     * Builds LiteRT-LM 0.20.1+ RepetitionPenaltyConfig(repetitionPenalty, presencePenalty, frequencyPenalty, windowSize)
     * via reflection so older SDK builds continue working cleanly.
     */
    private static Object buildLiteRtRepetitionPenaltyConfig(
        double repeatPenalty,
        double presencePenalty,
        double frequencyPenalty,
        int windowSize
    ) {
        float rep = repeatPenalty > 0.0
            ? (float) Math.max(1.0, Math.min(1.5, repeatPenalty))
            : 1.10f;
        float pres = (float) Math.max(-2.0, Math.min(2.0, presencePenalty));
        float freq = (float) Math.max(-2.0, Math.min(2.0, frequencyPenalty));
        int win = windowSize > 0 ? Math.max(16, Math.min(1024, windowSize)) : 128;
        if (rep <= 1.001f && Math.abs(pres) < 0.001f && Math.abs(freq) < 0.001f) {
            return null;
        }
        try {
            Class<?> repCls = Class.forName("com.google.ai.edge.litertlm.RepetitionPenaltyConfig");
            Constructor<?> ctor = repCls.getConstructor(
                Float.class,
                Float.class,
                Float.class,
                Integer.class
            );
            return ctor.newInstance(
                rep > 1.001f ? Float.valueOf(rep) : null,
                Math.abs(pres) >= 0.001f ? Float.valueOf(pres) : null,
                Math.abs(freq) >= 0.001f ? Float.valueOf(freq) : null,
                Integer.valueOf(win)
            );
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static EngineConfig createLiteRtEngineConfig(
        String modelPath,
        Backend mainBackend,
        Backend visionBackend,
        int maxTokens,
        String cacheDirPath,
        Object speculativeConfig
    ) {
        if (speculativeConfig != null) {
            try {
                Class<?> actCls = Class.forName("com.google.ai.edge.litertlm.ActivationDataType");
                Class<?> specCls = Class.forName("com.google.ai.edge.litertlm.SpeculativeDecodingConfig");
                Constructor<EngineConfig> ctor = EngineConfig.class.getConstructor(
                    String.class,
                    Backend.class,
                    Backend.class,
                    Backend.class,
                    Integer.class,
                    Integer.class,
                    String.class,
                    actCls,
                    specCls
                );
                return ctor.newInstance(
                    modelPath,
                    mainBackend,
                    visionBackend,
                    null,
                    Integer.valueOf(maxTokens),
                    null,
                    cacheDirPath,
                    null,
                    speculativeConfig
                );
            } catch (Throwable ignored) {}
        }
        return new EngineConfig(
            modelPath,
            mainBackend,
            visionBackend,
            null,
            maxTokens,
            null,
            cacheDirPath
        );
    }

    private static ConversationConfig createLiteRtConversationConfig(
        Contents sysContents,
        List<Message> initialMessages,
        SamplerConfig sampler,
        boolean speculativeEnabled
    ) {
        Object specCfg = buildLiteRtSpeculativeConfig(speculativeEnabled);
        if (specCfg != null) {
            try {
                Class<?> loraCls = Class.forName("com.google.ai.edge.litertlm.LoraConfig");
                Class<?> thinkCls = Class.forName("com.google.ai.edge.litertlm.ThinkingConfig");
                Class<?> specCls = Class.forName("com.google.ai.edge.litertlm.SpeculativeDecodingConfig");
                Constructor<ConversationConfig> ctor = ConversationConfig.class.getConstructor(
                    Contents.class,
                    List.class,
                    List.class,
                    SamplerConfig.class,
                    boolean.class,
                    List.class,
                    Map.class,
                    loraCls,
                    boolean.class,
                    Integer.class,
                    thinkCls,
                    boolean.class,
                    Boolean.class,
                    String.class,
                    specCls
                );
                return ctor.newInstance(
                    sysContents,
                    initialMessages,
                    Collections.emptyList(),
                    sampler,
                    false,
                    Collections.emptyList(),
                    Collections.emptyMap(),
                    null,
                    false,
                    null,
                    null,
                    false,
                    Boolean.valueOf(speculativeEnabled),
                    null,
                    specCfg
                );
            } catch (Throwable ignored) {}
        }
        return new ConversationConfig(
            sysContents,
            initialMessages,
            Collections.emptyList(),
            sampler
        );
    }

    private static boolean isLiteRtFixedContextError(Throwable t) {
        Throwable cur = t;
        int depth = 0;
        while (cur != null && depth < 6) {
            String msg = cur.getMessage();
            if (msg != null) {
                String lower = msg.toLowerCase(Locale.ROOT);
                if (lower.contains("max_num_tokens")
                    || lower.contains("maxnumtokens")
                    || lower.contains("kv_cache")
                    || lower.contains("kv cache")
                    || lower.contains("4096")
                    || lower.contains("context")
                    || lower.contains("sequence")
                    || lower.contains("exceed")
                    || lower.contains("out_of_range")
                    || lower.contains("invalid_argument")
                    || lower.contains("dimension")
                    || lower.contains("shape")) {
                    return true;
                }
            }
            cur = cur.getCause();
            depth++;
        }
        return false;
    }

    private void closeCachedLiteRtConversationLocked() {
        Conversation cached = cachedLiteRtConversation;
        cachedLiteRtConversation = null;
        cachedLiteRtEngineRef = null;
        cachedLiteRtSystemPrompt = null;
        cachedLiteRtSamplerKey = null;
        cachedLiteRtTranscript = null;
        cachedLiteRtLastAltAssistantFp = null;
        cachedLiteRtLastAltUserFp = null;
        if (cached != null && cached != activeLiteRtConversation) {
            try {
                cached.close();
            } catch (Throwable ignored) {
                // ignore
            }
        }
    }

    private static String stripLiteRtThinkingTags(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String cleaned = raw.replaceAll("(?is)<(think|thought)>[\\s\\S]*?</\\1>\\s*", "");
        return cleaned.trim();
    }

    private static String buildLiteRtMessageFingerprint(String role, String content, List<byte[]> images) {
        String safeRole = role != null ? role.trim().toLowerCase(Locale.ROOT) : "user";
        String safeContent = content != null ? content : "";
        StringBuilder sb = new StringBuilder();
        sb.append(safeRole).append(':').append(safeContent.length()).append(':');
        sb.append(sha256HexBytes(safeContent.getBytes(StandardCharsets.UTF_8)));
        if (images != null && !images.isEmpty()) {
            sb.append(":img=").append(images.size());
            for (byte[] img : images) {
                if (img != null && img.length > 0) {
                    sb.append(':').append(img.length).append(':').append(sha256HexBytes(img));
                }
            }
        }
        return sb.toString();
    }

    /**
     * Computes a message fingerprint from raw JSON (role + text + raw image strings)
     * without Base64-decoding historical images so LiteRT-LM cache checks stay zero-decode fast.
     */
    private static String buildLiteRtRawMessageFingerprint(String role, String content, JSONObject obj) {
        String safeRole = role != null ? role.trim().toLowerCase(Locale.ROOT) : "user";
        String safeContent = content != null ? content : "";
        StringBuilder sb = new StringBuilder(96);
        sb.append(safeRole).append(':').append(safeContent.length()).append(':');
        sb.append(sha256HexBytes(safeContent.getBytes(StandardCharsets.UTF_8)));
        if (obj != null && "user".equals(safeRole)) {
            JSONArray imagesArr = obj.optJSONArray("images");
            if (imagesArr != null && imagesArr.length() > 0) {
                sb.append(":rimg=").append(imagesArr.length());
                for (int i = 0; i < imagesArr.length(); i++) {
                    String s = imagesArr.optString(i, "");
                    if (!s.isEmpty()) {
                        sb.append(':').append(s.length()).append(':').append(sha256HexBytes(s.getBytes(StandardCharsets.UTF_8)));
                    }
                }
            }
            Object rawContent = obj.opt("content");
            if (rawContent instanceof JSONArray) {
                JSONArray parts = (JSONArray) rawContent;
                for (int i = 0; i < parts.length(); i++) {
                    JSONObject part = parts.optJSONObject(i);
                    if (part != null && "image_url".equals(part.optString("type"))) {
                        JSONObject imgObj = part.optJSONObject("image_url");
                        String url = imgObj != null ? imgObj.optString("url", "") : part.optString("image_url", "");
                        if (!url.isEmpty()) {
                            sb.append(":uimg=").append(url.length()).append(':').append(sha256HexBytes(url.getBytes(StandardCharsets.UTF_8)));
                        }
                    }
                }
            }
        }
        return sb.toString();
    }

    private static String stripLiteRtTurnContext(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        if (!raw.contains("<turn_context>")) return raw;
        return LITERT_TURN_CONTEXT_RE.matcher(raw).replaceFirst("").trim();
    }

    /**
     * Searches APK nativeLibraryDir and app-private litert_npu dir for a vendor dispatch library
     * (`libLiteRtDispatch_*.so`) so Backend.NPU is NEVER called without a dispatch runtime (prevents SIGABRT).
     */
    private String findLiteRtNpuDispatchDir() {
        File[] candidateDirs = new File[] {
            new File(host.getContext().getApplicationInfo().nativeLibraryDir),
            new File(host.getContext().getFilesDir(), "litert_npu")
        };
        for (File dir : candidateDirs) {
            if (!dir.isDirectory()) continue;
            File[] files = dir.listFiles();
            if (files == null) continue;
            for (File f : files) {
                String name = f.getName();
                if (name.startsWith("libLiteRtDispatch_") && name.endsWith(".so")) {
                    return dir.getAbsolutePath();
                }
            }
        }
        return null;
    }

    static boolean shouldSweepRamBeforeLiteRtLoad(long modelBytes, long availRamBytes) {
        return modelBytes > 2L * 1024L * 1024L * 1024L
            || (availRamBytes > 0L && (availRamBytes - modelBytes) < 2200L * 1024L * 1024L);
    }

    static int computeLiteRtReuseMaxAllowedTokens(int loadedMaxTokens) {
        if (loadedMaxTokens <= 0) return Integer.MAX_VALUE;
        return loadedMaxTokens <= 4096
            ? Math.min(2350, loadedMaxTokens - Math.max(1700, (loadedMaxTokens * 42) / 100))
            : (loadedMaxTokens - Math.max(1024, loadedMaxTokens / 4));
    }

    static boolean hasLiteRtReuseTokenHeadroom(int loadedMaxTokens, int usedTokens, int estIncomingTokens) {
        if (loadedMaxTokens <= 0) return true;
        return (usedTokens + estIncomingTokens) < computeLiteRtReuseMaxAllowedTokens(loadedMaxTokens);
    }

    static boolean matchesLiteRtCachedTranscript(
        List<String> incomingPrefixFingerprints,
        List<String> cachedTranscript,
        String lastAltAssistantFp,
        String lastAltUserFp
    ) {
        if (incomingPrefixFingerprints == null || cachedTranscript == null) return false;
        int fpCount = incomingPrefixFingerprints.size();
        if (fpCount != cachedTranscript.size()) return false;
        for (int i = 0; i < fpCount; i++) {
            String inFp = incomingPrefixFingerprints.get(i);
            String cachedFp = cachedTranscript.get(i);
            if (!Objects.equals(inFp, cachedFp)) {
                if (i == fpCount - 1
                    && lastAltAssistantFp != null
                    && Objects.equals(inFp, lastAltAssistantFp)) {
                    continue;
                }
                if ((i == fpCount - 2 || i == fpCount - 1)
                    && lastAltUserFp != null
                    && Objects.equals(inFp, lastAltUserFp)) {
                    continue;
                }
                return false;
            }
        }
        return true;
    }

    static void closeBackendQuietly(Object backend) {
        if (backend == null) return;
        if (backend instanceof AutoCloseable) {
            try {
                ((AutoCloseable) backend).close();
            } catch (Throwable ignored) {}
            return;
        }
        try {
            Method closeMethod = backend.getClass().getMethod("close");
            closeMethod.invoke(backend);
        } catch (Throwable ignored) {}
    }

    private static Backend createLiteRtNpuBackend(String dispatchDir) {
        try {
            Class<?> npuCls = Class.forName("com.google.ai.edge.litertlm.Backend$NPU");
            if (dispatchDir != null && !dispatchDir.isEmpty()) {
                try {
                    Constructor<?> ctor = npuCls.getConstructor(String.class);
                    Object inst = ctor.newInstance(dispatchDir);
                    if (inst instanceof Backend) return (Backend) inst;
                } catch (Throwable ignored) {}
            }
            try {
                Constructor<?> ctor = npuCls.getConstructor();
                Object inst = ctor.newInstance();
                if (inst instanceof Backend) return (Backend) inst;
            } catch (Throwable ignored) {}
        } catch (Throwable ignored) {}
        return null;
    }

    /**
     * Best-effort reflection probe using LiteRT-LM ModelInfo (0.18+ / 0.20.1 ModelInfo.from)
     * to detect model context ceilings before Engine.initialize(), skipping wasted oversized
     * init retries on 4096-fixed checkpoints.
     */
    private static int probeLiteRtModelMaxContext(String modelPath) {
        Object info = null;
        try {
            try {
                Class<?> infoCls = Class.forName("com.google.ai.edge.litertlm.ModelInfo");
                try {
                    Method m = infoCls.getMethod("from", String.class);
                    info = m.invoke(null, modelPath);
                } catch (Throwable ignored) {}
                if (info == null) {
                    try {
                        Method m = infoCls.getMethod("fromFile", String.class);
                        info = m.invoke(null, modelPath);
                    } catch (Throwable ignored) {}
                }
                if (info == null) {
                    try {
                        Field comp = infoCls.getField("Companion");
                        Object companion = comp.get(null);
                        try {
                            Method m = companion.getClass().getMethod("from", String.class);
                            info = m.invoke(companion, modelPath);
                        } catch (Throwable ignored) {
                            Method m = companion.getClass().getMethod("fromFile", String.class);
                            info = m.invoke(companion, modelPath);
                        }
                    } catch (Throwable ignored) {}
                }
            } catch (Throwable ignored) {}
            if (info == null) {
                try {
                    Method m = Engine.class.getMethod("getModelInfo", String.class);
                    info = m.invoke(null, modelPath);
                } catch (Throwable ignored) {}
            }
            if (info == null) return 0;
            String[] getters = new String[] { "maxContextTokens", "getMaxNumTokens", "getMaxTokens", "getContextLength" };
            for (String g : getters) {
                try {
                    Method gm = info.getClass().getMethod(g);
                    Object val = gm.invoke(info);
                    if (val instanceof Number) {
                        int n = ((Number) val).intValue();
                        if (n >= 512 && n <= 262144) return n;
                    }
                } catch (Throwable ignored) {}
            }
        } catch (Throwable ignored) {
        } finally {
            if (info instanceof AutoCloseable) {
                try {
                    ((AutoCloseable) info).close();
                } catch (Throwable ignored) {}
            }
        }
        return 0;
    }


    public boolean unload() {
        // Cancel any active streaming/blocking conversation and close HTTP server BEFORE acquiring liteRtLock
        // so runLiteRtInferenceBlocking releases liteRtLock immediately instead of stalling up to 5 minutes.
        Conversation preCancelConv = activeLiteRtConversation;
        stopLiteRtHttpBridge();
        if (preCancelConv != null) {
            try {
                preCancelConv.cancelProcess();
            } catch (Throwable ignored) {
                // ignore
            }
        }
        synchronized (liteRtLock) {
            Conversation conv = activeLiteRtConversation;
            activeLiteRtConversation = null;
            Engine eng = liteRtEngine;
            liteRtEngine = null;
            boolean wasLoaded = (eng != null || conv != null || preCancelConv != null || cachedLiteRtConversation != null);
            stopLiteRtHttpBridge();
            liteRtLoadedModel = "";
            liteRtLoadedPath = "";
            liteRtActiveBackend = "";
            liteRtLoadedMaxTokens = 0;
            liteRtRequestedMaxTokens = 0;
            liteRtContextFallbackApplied = false;
            liteRtContextFallbackReason = "";
            liteRtHasVision = false;
            liteRtSpeculativeEnabled = false;
            liteRtCancelRequested = false;
            Conversation cachedConv = cachedLiteRtConversation;
            closeCachedLiteRtConversationLocked();
            if (conv != null && conv != cachedConv) {
                try {
                    conv.cancelProcess();
                } catch (Throwable ignored) {
                    // ignore
                }
                try {
                    conv.close();
                } catch (Throwable ignored) {
                    // ignore
                }
            }
            if (eng != null) {
                try {
                    eng.close();
                } catch (Throwable ignored) {
                    // ignore
                }
            }
            return wasLoaded;
        }
    }

    private void stopLiteRtHttpBridge() {
        ServerSocket srv = liteRtHttpServer;
        liteRtHttpServer = null;
        if (srv != null) {
            try {
                srv.close();
            } catch (Exception ignored) {
                // ignore
            }
        }
    }

    private boolean startLiteRtHttpBridge(int port) {
        stopLiteRtHttpBridge();
        ServerSocket server = null;
        for (int attempt = 0; attempt < 5; attempt++) {
            ServerSocket candidate = null;
            try {
                candidate = new ServerSocket();
                candidate.setReuseAddress(true);
                candidate.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), port), 16);
                if (!candidate.isBound()) {
                    throw new IOException("ServerSocket failed to bind on port " + port);
                }
                server = candidate;
                break;
            } catch (Exception ignored) {
                if (candidate != null) {
                    try {
                        candidate.close();
                    } catch (Exception ignoredClose) {
                        // ignore
                    }
                }
                try {
                    Thread.sleep(200L);
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    break;
                }
            }
        }
        if (server == null || !server.isBound() || server.isClosed()) {
            return false;
        }
        final ServerSocket boundServer = server;
        liteRtHttpServer = boundServer;
        liteRtHttpPort = port;
        host.getIoExecutor().execute(() -> {
            try {
                while (liteRtHttpServer == boundServer && !boundServer.isClosed()) {
                    try {
                        Socket client = boundServer.accept();
                        host.getIoExecutor().execute(() -> handleLiteRtHttpClient(client));
                    } catch (Exception ignored) {
                        break;
                    }
                }
            } finally {
                if (!boundServer.isClosed()) {
                    try {
                        boundServer.close();
                    } catch (Exception ignored) {
                        // ignore
                    }
                }
            }
        });
        return true;
    }

    private byte[] readChunkedBody(InputStream in, int maxBytes) throws IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        while (true) {
            StringBuilder lenLine = new StringBuilder();
            int prev = -1, cur;
            while ((cur = in.read()) != -1) {
                if (prev == '\r' && cur == '\n') break;
                if (cur != '\r') lenLine.append((char) cur);
                prev = cur;
                if (lenLine.length() > 64) {
                    throw new IOException("INVALID_CHUNK_HEADER");
                }
            }
            if (cur == -1 && lenLine.length() == 0) break;
            String hex = lenLine.toString().trim();
            int semi = hex.indexOf(';');
            if (semi >= 0) hex = hex.substring(0, semi).trim();
            if (hex.isEmpty()) break;
            final long parsedSize;
            try {
                parsedSize = Long.parseLong(hex, 16);
            } catch (NumberFormatException nfe) {
                throw new IOException("INVALID_CHUNK_SIZE", nfe);
            }
            if (parsedSize < 0L || parsedSize > (long) maxBytes) {
                throw new IOException("PAYLOAD_TOO_LARGE");
            }
            int chunkSize = (int) parsedSize;
            if (chunkSize == 0) {
                // Consume trailing CRLF
                in.read();
                in.read();
                break;
            }
            if (chunkSize > maxBytes - out.size()) {
                throw new IOException("PAYLOAD_TOO_LARGE");
            }
            byte[] buf = new byte[Math.min(chunkSize, 16384)];
            int remaining = chunkSize;
            while (remaining > 0) {
                int n = in.read(buf, 0, Math.min(buf.length, remaining));
                if (n == -1) {
                    throw new IOException("UNEXPECTED_CHUNK_EOF");
                }
                out.write(buf, 0, n);
                remaining -= n;
            }
            // Consume chunk trailing CRLF
            int cr = in.read();
            if (cr == '\r') in.read();
        }
        return out.toByteArray();
    }

    private void handleLiteRtHttpClient(Socket socket) {
        try (Socket s = socket) {
            s.setSoTimeout(120_000);
            BufferedInputStream in = new BufferedInputStream(s.getInputStream());
            OutputStream out = s.getOutputStream();
            String corsOrigin = null;
            boolean responseSent = false;
            try {
                ByteArrayOutputStream headerBuf = new ByteArrayOutputStream();
                int prev3 = -1, prev2 = -1, prev1 = -1, cur;
                while ((cur = in.read()) != -1) {
                    headerBuf.write(cur);
                    if (prev3 == '\r' && prev2 == '\n' && prev1 == '\r' && cur == '\n') break;
                    if (headerBuf.size() > 65536) {
                        JSONObject errObj = new JSONObject();
                        errObj.put("error", "Headers too large");
                        writeHttpResponse(out, 431, "Request Header Fields Too Large", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), null);
                        return;
                    }
                    prev3 = prev2;
                    prev2 = prev1;
                    prev1 = cur;
                }
                String headerText = headerBuf.toString(StandardCharsets.UTF_8.name());
                if (headerText.trim().isEmpty()) return;

                String[] lines = headerText.split("\r\n");
                String[] reqLine = lines[0].split(" ");
                if (reqLine.length < 2) return;
                String method = reqLine[0].toUpperCase(Locale.ROOT);
                String path = reqLine[1].split("\\?")[0];

                int contentLength = 0;
                boolean hasContentLength = false;
                boolean isChunked = false;
                String hostHeader = "";
                String originHeader = "";
                String authHeader = "";
                for (int i = 1; i < lines.length; i++) {
                    int colon = lines[i].indexOf(':');
                    if (colon > 0) {
                        String k = lines[i].substring(0, colon).trim().toLowerCase(Locale.ROOT);
                        String v = lines[i].substring(colon + 1).trim();
                        if ("content-length".equals(k)) {
                            hasContentLength = true;
                            try {
                                contentLength = Integer.parseInt(v);
                            } catch (Exception ignored) {
                                contentLength = -1;
                            }
                        } else if ("transfer-encoding".equals(k) && v.toLowerCase(Locale.ROOT).contains("chunked")) {
                            isChunked = true;
                        } else if ("host".equals(k)) {
                            hostHeader = v;
                        } else if ("origin".equals(k)) {
                            originHeader = v;
                        } else if ("authorization".equals(k)) {
                            authHeader = v;
                        }
                    }
                }

                if (!host.isAllowedLocalHttpHostHeader(hostHeader)) {
                    JSONObject errObj = new JSONObject();
                    errObj.put("error", "Forbidden Host");
                    writeHttpResponse(out, 403, "Forbidden", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), null);
                    return;
                }
                if (!originHeader.isEmpty()) {
                    corsOrigin = resolveSafeLocalCorsOrigin(originHeader);
                    if (corsOrigin == null) {
                        JSONObject errObj = new JSONObject();
                        errObj.put("error", "Forbidden Origin");
                        writeHttpResponse(out, 403, "Forbidden", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), null);
                        return;
                    }
                }

                if ("OPTIONS".equals(method)) {
                    writeHttpResponse(out, 204, "No Content", "text/plain", new byte[0], corsOrigin);
                    return;
                }

                final int maxBodyBytes = 16 * 1024 * 1024;
                if (hasContentLength && contentLength < 0) {
                    JSONObject errObj = new JSONObject();
                    errObj.put("error", "Invalid Content-Length");
                    writeHttpResponse(out, 400, "Bad Request", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    return;
                }
                if (contentLength > maxBodyBytes) {
                    JSONObject errObj = new JSONObject();
                    errObj.put("error", "Payload too large");
                    writeHttpResponse(out, 413, "Payload Too Large", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    return;
                }

                String bodyStr = "";
                if (isChunked) {
                    try {
                        bodyStr = new String(readChunkedBody(in, maxBodyBytes), StandardCharsets.UTF_8);
                    } catch (IOException ioEx) {
                        if ("PAYLOAD_TOO_LARGE".equals(ioEx.getMessage())) {
                            JSONObject errObj = new JSONObject();
                            errObj.put("error", "Payload too large");
                            writeHttpResponse(out, 413, "Payload Too Large", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                            return;
                        }
                        throw ioEx;
                    }
                } else if (contentLength > 0) {
                    ByteArrayOutputStream bodyBaos = new ByteArrayOutputStream(Math.min(contentLength, 65536));
                    byte[] bodyChunk = new byte[16384];
                    int remaining = contentLength;
                    while (remaining > 0) {
                        int n = in.read(bodyChunk, 0, Math.min(bodyChunk.length, remaining));
                        if (n == -1) {
                            JSONObject errObj = new JSONObject();
                            errObj.put("error", "Incomplete request body");
                            writeHttpResponse(out, 400, "Bad Request", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                            return;
                        }
                        bodyBaos.write(bodyChunk, 0, n);
                        remaining -= n;
                    }
                    bodyStr = new String(bodyBaos.toByteArray(), StandardCharsets.UTF_8);
                }

                if ("/health".equals(path)) {
                    JSONObject okObj = new JSONObject();
                    okObj.put("status", liteRtEngine != null ? "ok" : "unavailable");
                    okObj.put("engine", "litertlm");
                    okObj.put("model", liteRtLoadedModel);
                    writeHttpResponse(out, 200, "OK", "application/json", okObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    responseSent = true;
                    return;
                }

                String expectedToken = host.getOrCreateLocalLlmApiToken();
                String providedToken = "";
                if (authHeader.regionMatches(true, 0, "Bearer ", 0, 7)) {
                    providedToken = authHeader.substring(7).trim();
                }
                if (providedToken.isEmpty()
                    || !MessageDigest.isEqual(
                        providedToken.getBytes(StandardCharsets.UTF_8),
                        expectedToken.getBytes(StandardCharsets.UTF_8)
                    )) {
                    JSONObject unauth = new JSONObject();
                    unauth.put("error", "Unauthorized");
                    writeHttpResponse(out, 401, "Unauthorized", "application/json", unauth.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    responseSent = true;
                    return;
                }

                if ("/v1/models".equals(path) || "/models".equals(path)) {
                    JSONObject item = new JSONObject();
                    item.put("id", liteRtLoadedModel.isEmpty() ? "litert-local" : liteRtLoadedModel);
                    item.put("object", "model");
                    JSONArray arr = new JSONArray();
                    arr.put(item);
                    JSONObject resp = new JSONObject();
                    resp.put("object", "list");
                    resp.put("data", arr);
                    writeHttpResponse(out, 200, "OK", "application/json", resp.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    responseSent = true;
                    return;
                }

                if ("POST".equals(method) && (path.endsWith("/chat/completions") || "/chat/completions".equals(path))) {
                    JSONObject reqJson = new JSONObject(bodyStr.isEmpty() ? "{}" : bodyStr);
                    JSONArray msgs = reqJson.optJSONArray("messages");
                    double temp = Math.max(0.0, Math.min(1.5, reqJson.optDouble("temperature", 0.8)));
                    double topP = Math.max(0.1, Math.min(0.98, reqJson.optDouble("top_p", 0.95)));
                    int rawTopK = reqJson.optInt("top_k", 64);
                    int topK = rawTopK <= 0 ? 64 : Math.max(1, Math.min(128, rawTopK));
                    if (topK == 1 && temp > 0.05) {
                        topK = 40;
                    }
                    int seed = reqJson.optInt("seed", -1);
                    double repeatPenalty = reqJson.optDouble("repeat_penalty", 1.10);
                    double presencePenalty = reqJson.optDouble("presence_penalty", 0.0);
                    double frequencyPenalty = reqJson.optDouble("frequency_penalty", 0.0);
                    int repeatLastN = reqJson.optInt("repeat_last_n", 128);
                    boolean wantStream = reqJson.optBoolean("stream", false);

                    StringBuilder sysBuilder = new StringBuilder();
                    JSONArray chatMsgs = new JSONArray();
                    if (msgs != null) {
                        for (int i = 0; i < msgs.length(); i++) {
                            JSONObject m = msgs.optJSONObject(i);
                            if (m == null) continue;
                            String role = m.optString("role", "user").toLowerCase(Locale.ROOT);
                            Object rawMsgContent = m.opt("content");
                            String content = extractOpenAiMessageText(rawMsgContent);
                            if ("system".equals(role) || "developer".equals(role)) {
                                if (sysBuilder.length() > 0) sysBuilder.append("\n\n");
                                sysBuilder.append(content);
                            } else {
                                JSONObject cleanM = new JSONObject();
                                cleanM.put("role", role);
                                cleanM.put("content", rawMsgContent instanceof JSONArray ? rawMsgContent : content);
                                chatMsgs.put(cleanM);
                            }
                        }
                    }

                    String replyText = runLiteRtInferenceBlocking(
                        sysBuilder.toString(),
                        chatMsgs,
                        temp,
                        topP,
                        topK,
                        seed,
                        repeatPenalty,
                        presencePenalty,
                        frequencyPenalty,
                        repeatLastN
                    );
                    String modelId = liteRtLoadedModel.isEmpty() ? "litert-local" : liteRtLoadedModel;
                    long created = System.currentTimeMillis() / 1000L;
                    String id = "chatcmpl-litert-" + created;

                    if (wantStream) {
                        JSONObject delta1 = new JSONObject();
                        delta1.put("role", "assistant");
                        delta1.put("content", replyText);
                        JSONObject choice1 = new JSONObject();
                        choice1.put("index", 0);
                        choice1.put("delta", delta1);
                        choice1.put("finish_reason", JSONObject.NULL);
                        JSONObject chunk1 = new JSONObject();
                        chunk1.put("id", id);
                        chunk1.put("object", "chat.completion.chunk");
                        chunk1.put("created", created);
                        chunk1.put("model", modelId);
                        chunk1.put("choices", new JSONArray().put(choice1));

                        JSONObject choice2 = new JSONObject();
                        choice2.put("index", 0);
                        choice2.put("delta", new JSONObject());
                        choice2.put("finish_reason", "stop");
                        JSONObject chunk2 = new JSONObject();
                        chunk2.put("id", id);
                        chunk2.put("object", "chat.completion.chunk");
                        chunk2.put("created", created);
                        chunk2.put("model", modelId);
                        chunk2.put("choices", new JSONArray().put(choice2));

                        String sse = "data: " + chunk1.toString() + "\n\n"
                            + "data: " + chunk2.toString() + "\n\n"
                            + "data: [DONE]\n\n";
                        writeHttpResponse(out, 200, "OK", "text/event-stream; charset=utf-8", sse.getBytes(StandardCharsets.UTF_8), corsOrigin);
                    } else {
                        JSONObject msgObj = new JSONObject();
                        msgObj.put("role", "assistant");
                        msgObj.put("content", replyText);
                        JSONObject choice = new JSONObject();
                        choice.put("index", 0);
                        choice.put("message", msgObj);
                        choice.put("finish_reason", "stop");
                        JSONObject resp = new JSONObject();
                        resp.put("id", id);
                        resp.put("object", "chat.completion");
                        resp.put("created", created);
                        resp.put("model", modelId);
                        resp.put("choices", new JSONArray().put(choice));
                        writeHttpResponse(out, 200, "OK", "application/json", resp.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    }
                    responseSent = true;
                    return;
                }

                JSONObject notFound = new JSONObject();
                notFound.put("error", "Not found: " + path);
                writeHttpResponse(out, 404, "Not Found", "application/json", notFound.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                responseSent = true;
            } catch (Throwable e) {
                if (!responseSent && !s.isClosed()) {
                    try {
                        JSONObject errObj = new JSONObject();
                        JSONObject inner = new JSONObject();
                        inner.put("message", e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName());
                        errObj.put("error", inner);
                        writeHttpResponse(out, 500, "Internal Server Error", "application/json", errObj.toString().getBytes(StandardCharsets.UTF_8), corsOrigin);
                    } catch (Exception ignored) {
                        // ignore
                    }
                }
            }
        } catch (Throwable ignoredOuter) {
            // socket closed or failed to configure
        }
    }

    private String extractOpenAiMessageText(Object rawContent) {
        if (rawContent == null || rawContent == JSONObject.NULL) return "";
        if (rawContent instanceof String) return (String) rawContent;
        if (rawContent instanceof JSONArray) {
            JSONArray arr = (JSONArray) rawContent;
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject part = arr.optJSONObject(i);
                if (part != null && part.has("text")) {
                    if (sb.length() > 0) sb.append("\n");
                    sb.append(part.optString("text", ""));
                }
            }
            return sb.toString();
        }
        return String.valueOf(rawContent);
    }

    private void writeHttpResponse(OutputStream out, int code, String reason, String contentType, byte[] body, String corsOrigin) throws Exception {
        StringBuilder sb = new StringBuilder();
        sb.append("HTTP/1.1 ").append(code).append(' ').append(reason).append("\r\n");
        sb.append("Content-Type: ").append(contentType).append("\r\n");
        sb.append("Content-Length: ").append(body.length).append("\r\n");
        if (corsOrigin != null && !corsOrigin.isEmpty()) {
            sb.append("Access-Control-Allow-Origin: ").append(corsOrigin).append("\r\n");
            sb.append("Vary: Origin\r\n");
            sb.append("Access-Control-Allow-Headers: Authorization, Content-Type\r\n");
            sb.append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
        }
        sb.append("Connection: close\r\n\r\n");
        out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
        if (body.length > 0) out.write(body);
        out.flush();
    }

    private static byte[] decodeBase64ImageUrl(String raw) {
        if (raw == null) return null;
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) return null;
        int commaIdx = trimmed.indexOf(',');
        String b64 = (trimmed.startsWith("data:") && commaIdx >= 0)
            ? trimmed.substring(commaIdx + 1)
            : trimmed;
        try {
            byte[] decoded = android.util.Base64.decode(b64, android.util.Base64.DEFAULT);
            return (decoded != null && decoded.length > 0) ? decoded : null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static List<byte[]> extractMessageImages(JSONObject obj) {
        List<byte[]> out = new ArrayList<>();
        if (obj == null) return out;
        JSONArray imagesArr = obj.optJSONArray("images");
        if (imagesArr != null) {
            for (int i = 0; i < imagesArr.length(); i++) {
                byte[] bytes = decodeBase64ImageUrl(imagesArr.optString(i, ""));
                if (bytes != null) out.add(bytes);
            }
        }
        Object rawContent = obj.opt("content");
        if (rawContent instanceof JSONArray) {
            JSONArray parts = (JSONArray) rawContent;
            for (int i = 0; i < parts.length(); i++) {
                JSONObject part = parts.optJSONObject(i);
                if (part != null && "image_url".equals(part.optString("type"))) {
                    JSONObject imgObj = part.optJSONObject("image_url");
                    String url = imgObj != null ? imgObj.optString("url", "") : part.optString("image_url", "");
                    byte[] bytes = decodeBase64ImageUrl(url);
                    if (bytes != null) out.add(bytes);
                }
            }
        }
        return out;
    }

    private Object buildLiteRtMultimodalContents(String text, List<byte[]> images) {
        if (images == null || images.isEmpty() || !liteRtHasVision) {
            return null;
        }
        try {
            Class<?> contentsCls = Class.forName("com.google.ai.edge.litertlm.Contents");
            Class<?> imageBytesCls = Class.forName("com.google.ai.edge.litertlm.Content$ImageBytes");
            Class<?> textCls = Class.forName("com.google.ai.edge.litertlm.Content$Text");
            List<Object> items = new ArrayList<>();
            for (byte[] bytes : images) {
                if (bytes != null && bytes.length > 0) {
                    items.add(imageBytesCls.getConstructor(byte[].class).newInstance((Object) bytes));
                }
            }
            if (items.isEmpty()) return null;
            items.add(textCls.getConstructor(String.class).newInstance(text != null ? text : ""));
            Field compField = contentsCls.getField("Companion");
            Object companion = compField.get(null);
            Method ofMethod = companion.getClass().getMethod("of", List.class);
            return ofMethod.invoke(companion, items);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private Message buildLiteRtUserMessage(String text, List<byte[]> images) {
        String safeText = text != null ? text : "";
        if (images != null && !images.isEmpty() && liteRtHasVision) {
            Object contentsObj = buildLiteRtMultimodalContents(safeText, images);
            if (contentsObj instanceof Contents) {
                try {
                    Method userContentsMethod = Message.Companion.getClass().getMethod("user", Contents.class);
                    Object built = userContentsMethod.invoke(Message.Companion, contentsObj);
                    if (built instanceof Message) {
                        return (Message) built;
                    }
                } catch (Throwable ignored) {
                    // Fallback to plain text Message if SDK overload differs
                }
            }
        }
        return Message.Companion.user(safeText);
    }

    private static int estimateLiteRtTokens(String text) {
        if (text == null || text.isEmpty()) return 0;
        int cjkOrHangul = 0;
        int len = text.length();
        for (int i = 0; i < len; i++) {
            char c = text.charAt(i);
            if ((c >= 0xAC00 && c <= 0xD7AF)
                || (c >= 0x4E00 && c <= 0x9FFF)
                || (c >= 0x3400 && c <= 0x4DBF)
                || (c >= 0x3040 && c <= 0x30FF)
                || (c >= 0x3130 && c <= 0x318F)
                || (c >= 0x1100 && c <= 0x11FF)
                || (c >= 0xF900 && c <= 0xFAFF)) {
                cjkOrHangul++;
            }
        }
        int other = len - cjkOrHangul;
        return Math.max(1, (int) Math.ceil(cjkOrHangul * 1.25 + other * 0.35)) + 8;
    }

    private static String sanitizeStreamUtf16(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        int len = raw.length();
        StringBuilder cleaned = new StringBuilder(len);
        for (int i = 0; i < len; i++) {
            char c = raw.charAt(i);
            if (c == '\uFFFD') continue;
            if (Character.isHighSurrogate(c)) {
                if (i + 1 < len && Character.isLowSurrogate(raw.charAt(i + 1))) {
                    cleaned.append(c);
                    cleaned.append(raw.charAt(++i));
                }
            } else if (!Character.isLowSurrogate(c)) {
                cleaned.append(c);
            }
        }
        return cleaned.toString();
    }

    /**
     * Emits only complete UTF-16 code-point / Hangul-Jamo / combining-mark boundaries so
     * incremental LiteRT-LM callbacks never push dangling surrogates, half-assembled characters,
     * or UTF-8 replacement characters (\uFFFD) to WebView.
     */
    private static String drainSafeUtf16Chunk(StringBuilder pendingEmit, boolean flushAll) {
        int len = pendingEmit.length();
        if (len == 0) return "";
        if (!flushAll) {
            int end = len;
            int lookback = 0;
            while (end > 0 && lookback < 8) {
                char last = pendingEmit.charAt(end - 1);
                int type = Character.getType(last);
                boolean isCombining = type == Character.NON_SPACING_MARK
                    || type == Character.COMBINING_SPACING_MARK
                    || type == Character.ENCLOSING_MARK;
                boolean isTrailingJamo = (last >= 0x1100 && last <= 0x11FF)
                    || (last >= 0xA960 && last <= 0xA97F)
                    || (last >= 0xD7B0 && last <= 0xD7FF);
                boolean isSpecialJoiner = (last == '\u200D') || (last >= 0xFE00 && last <= 0xFE0F);
                if (Character.isHighSurrogate(last)
                    || last == '\uFFFD'
                    || isCombining
                    || isTrailingJamo
                    || isSpecialJoiner) {
                    end--;
                    lookback++;
                } else {
                    break;
                }
            }
            if (end <= 0) return "";
            String out = pendingEmit.substring(0, end);
            pendingEmit.delete(0, end);
            return sanitizeStreamUtf16(out);
        }
        String out = sanitizeStreamUtf16(pendingEmit.toString());
        pendingEmit.setLength(0);
        return out;
    }

    private static String normalizeRepetitionWord(String rawWord) {
        if (rawWord == null || rawWord.isEmpty()) return "";
        int s = 0;
        int e = rawWord.length();
        while (s < e && !Character.isLetterOrDigit(rawWord.charAt(s))) s++;
        while (e > s && !Character.isLetterOrDigit(rawWord.charAt(e - 1))) e--;
        if (s >= e) return "";
        return rawWord.substring(s, e).toLowerCase(Locale.ROOT);
    }

    /**
     * Detects degeneration loops at the tail of acc:
     * 1) 1-4 word n-gram repetition (4-5+ consecutive repeats)
     * 2) Character-level periodic repetition without spaces (e.g. "멍멍멍멍멍멍")
     * 3) Short-window 1-2 word dominance collapse (e.g. "뺨 배 뺨 뺨 배 뺨...")
     * Returns the cut index right after the initial occurrence so generation can abort cleanly.
     */
    private static int findPathologicalRepetitionCutIndex(StringBuilder acc) {
        int len = acc.length();
        if (len < 16) return -1;

        int tailOffset = Math.max(0, len - 800);
        String tail = acc.substring(tailOffset);
        int tailLen = tail.length();

        List<String> words = new ArrayList<>();
        List<Integer> wordStarts = new ArrayList<>();
        List<Integer> wordEnds = new ArrayList<>();
        int idx = 0;
        while (idx < tailLen) {
            while (idx < tailLen && Character.isWhitespace(tail.charAt(idx))) idx++;
            if (idx >= tailLen) break;
            int start = idx;
            while (idx < tailLen && !Character.isWhitespace(tail.charAt(idx))) idx++;
            String norm = normalizeRepetitionWord(tail.substring(start, idx));
            if (!norm.isEmpty()) {
                words.add(norm);
                wordStarts.add(start);
                wordEnds.add(idx);
            }
        }

        int wordCount = words.size();
        for (int n = 1; n <= 4; n++) {
            int minRepeats = (n == 1)
                ? (wordCount > 0 && words.get(wordCount - 1).length() >= 3 ? 4 : 5)
                : 4;
            if (wordCount < n * minRepeats) continue;
            int patStart = wordCount - n;
            int repeats = 1;
            int pos = patStart - n;
            while (pos >= 0) {
                boolean match = true;
                for (int k = 0; k < n; k++) {
                    if (!words.get(pos + k).equals(words.get(patStart + k))) {
                        match = false;
                        break;
                    }
                }
                if (!match) break;
                repeats++;
                pos -= n;
            }
            if (repeats >= minRepeats) {
                int firstMatchIdx = pos + n;
                int keepEndIdx = (n == 1 && words.get(patStart).length() <= 1)
                    ? Math.min(wordCount - 1, firstMatchIdx + 1)
                    : Math.min(wordCount - 1, firstMatchIdx + n - 1);
                return tailOffset + wordEnds.get(keepEndIdx);
            }
        }

        for (int u = 1; u <= 32; u++) {
            int minRepeats = (u == 1) ? 6 : 5;
            if (len < u * minRepeats) continue;
            boolean hasWordChar = false;
            int unitStart = len - u;
            for (int k = 0; k < u; k++) {
                if (Character.isLetterOrDigit(acc.charAt(unitStart + k))) {
                    hasWordChar = true;
                    break;
                }
            }
            if (!hasWordChar) continue;
            int repeats = 1;
            int pos = unitStart - u;
            while (pos >= 0) {
                boolean match = true;
                for (int k = 0; k < u; k++) {
                    if (acc.charAt(pos + k) != acc.charAt(unitStart + k)) {
                        match = false;
                        break;
                    }
                }
                if (!match) break;
                repeats++;
                pos -= u;
            }
            if (repeats >= minRepeats) {
                int firstRepeatStart = pos + u;
                return Math.min(len, firstRepeatStart + (u == 1 ? u * 2 : u));
            }
        }

        if (wordCount >= 14) {
            int winStart = Math.max(0, wordCount - 16);
            int winLen = wordCount - winStart;
            Map<String, Integer> freq = new HashMap<>();
            for (int i = winStart; i < wordCount; i++) {
                String w = words.get(i);
                freq.put(w, (freq.get(w) != null ? freq.get(w) : 0) + 1);
            }
            String top1Word = null;
            String top2Word = null;
            int top1Count = 0;
            int top2Count = 0;
            for (Map.Entry<String, Integer> entry : freq.entrySet()) {
                int c = entry.getValue();
                if (c > top1Count) {
                    top2Count = top1Count;
                    top2Word = top1Word;
                    top1Count = c;
                    top1Word = entry.getKey();
                } else if (c > top2Count) {
                    top2Count = c;
                    top2Word = entry.getKey();
                }
            }
            boolean dominantSingle = top1Count >= 10 && winLen <= 16;
            boolean dominantPair = (top1Count + top2Count) >= 14 && winLen <= 16;
            if (dominantSingle || dominantPair) {
                int burstStart = wordCount - 1;
                int nonDomBudget = 1;
                for (int i = wordCount - 1; i >= 0; i--) {
                    String w = words.get(i);
                    boolean inDom = w.equals(top1Word) || (dominantPair && w.equals(top2Word));
                    if (inDom) {
                        burstStart = i;
                    } else if (nonDomBudget > 0) {
                        nonDomBudget--;
                        burstStart = i;
                    } else {
                        break;
                    }
                }
                int keepIdx = Math.min(wordCount - 1, burstStart + 1);
                return tailOffset + wordEnds.get(keepIdx);
            }
        }

        return -1;
    }

    private String sendLiteRtConversation(
        Conversation conv,
        String fallbackText,
        List<byte[]> images,
        String requestId,
        Object repPenaltyCfg
    ) throws Exception {
        lastLiteRtRepetitionAborted = false;
        lastLiteRtUtf8Corrupted = false;
        Object contentsPayload = buildLiteRtMultimodalContents(fallbackText, images);
        Message messagePayload = buildLiteRtUserMessage(fallbackText, images);

        if (requestId != null && !requestId.isEmpty()) {
            try {
                Class<?> cbCls = cachedLiteRtCallbackCls;
                if (cbCls == null) {
                    cbCls = Class.forName("com.google.ai.edge.litertlm.MessageCallback");
                    cachedLiteRtCallbackCls = cbCls;
                }
                Class<?> convCls = conv.getClass();
                if (cachedLiteRtConvCls != convCls) {
                    Method foundStr = null;
                    Method foundMsg = null;
                    Method foundContents = null;
                    Method foundStrRep = null;
                    Method foundMsgRep = null;
                    Method foundContentsRep = null;
                    Class<?> repPenaltyCls = null;
                    try {
                        repPenaltyCls = Class.forName("com.google.ai.edge.litertlm.RepetitionPenaltyConfig");
                    } catch (Throwable ignored) {}
                    for (Method m : convCls.getMethods()) {
                        if (!"sendMessageAsync".equals(m.getName())) continue;
                        Class<?>[] pts = m.getParameterTypes();
                        if (pts.length == 2 && pts[1].isAssignableFrom(cbCls)) {
                            if (foundStr == null && pts[0].isAssignableFrom(String.class)) {
                                foundStr = m;
                            } else if (foundMsg == null && pts[0].isAssignableFrom(Message.class)) {
                                foundMsg = m;
                            } else if (foundContents == null && Contents.class.isAssignableFrom(pts[0])) {
                                foundContents = m;
                            }
                        } else if (pts.length == 4
                            && repPenaltyCls != null
                            && pts[1].isAssignableFrom(cbCls)
                            && Map.class.isAssignableFrom(pts[2])
                            && pts[3].isAssignableFrom(repPenaltyCls)) {
                            if (foundStrRep == null && pts[0].isAssignableFrom(String.class)) {
                                foundStrRep = m;
                            } else if (foundMsgRep == null && pts[0].isAssignableFrom(Message.class)) {
                                foundMsgRep = m;
                            } else if (foundContentsRep == null && Contents.class.isAssignableFrom(pts[0])) {
                                foundContentsRep = m;
                            }
                        }
                    }
                    cachedLiteRtSendAsyncStr = foundStr;
                    cachedLiteRtSendAsyncMsg = foundMsg;
                    cachedLiteRtSendAsyncContents = foundContents;
                    cachedLiteRtSendAsyncStrRep = foundStrRep;
                    cachedLiteRtSendAsyncMsgRep = foundMsgRep;
                    cachedLiteRtSendAsyncContentsRep = foundContentsRep;
                    cachedLiteRtConvCls = convCls;
                }
                Method asyncMethod = null;
                boolean usesRepOverload = false;
                Object payloadArg = fallbackText;
                if (contentsPayload != null) {
                    if (repPenaltyCfg != null && cachedLiteRtSendAsyncMsgRep != null) {
                        asyncMethod = cachedLiteRtSendAsyncMsgRep;
                        payloadArg = messagePayload;
                        usesRepOverload = true;
                    } else if (repPenaltyCfg != null && cachedLiteRtSendAsyncContentsRep != null) {
                        asyncMethod = cachedLiteRtSendAsyncContentsRep;
                        payloadArg = contentsPayload;
                        usesRepOverload = true;
                    } else if (cachedLiteRtSendAsyncMsg != null) {
                        asyncMethod = cachedLiteRtSendAsyncMsg;
                        payloadArg = messagePayload;
                    } else if (cachedLiteRtSendAsyncContents != null) {
                        asyncMethod = cachedLiteRtSendAsyncContents;
                        payloadArg = contentsPayload;
                    }
                } else {
                    if (repPenaltyCfg != null && cachedLiteRtSendAsyncStrRep != null) {
                        asyncMethod = cachedLiteRtSendAsyncStrRep;
                        payloadArg = fallbackText;
                        usesRepOverload = true;
                    } else if (repPenaltyCfg != null && cachedLiteRtSendAsyncMsgRep != null) {
                        asyncMethod = cachedLiteRtSendAsyncMsgRep;
                        payloadArg = messagePayload;
                        usesRepOverload = true;
                    } else if (cachedLiteRtSendAsyncStr != null) {
                        asyncMethod = cachedLiteRtSendAsyncStr;
                        payloadArg = fallbackText;
                    } else if (cachedLiteRtSendAsyncMsg != null) {
                        asyncMethod = cachedLiteRtSendAsyncMsg;
                        payloadArg = messagePayload;
                    }
                }
                if (asyncMethod != null) {
                    final StringBuilder acc = new StringBuilder(1024);
                    final StringBuilder pendingEmit = new StringBuilder(128);
                    final long[] lastEmitNs = new long[] { 0L };
                    final long EMIT_INTERVAL_NS = 36_000_000L; // ~28fps UI coalescing to avoid per-token WebView bridge overhead
                    final CountDownLatch latch = new CountDownLatch(1);
                    final Throwable[] errBox = new Throwable[1];
                    Object cbProxy = java.lang.reflect.Proxy.newProxyInstance(
                        cbCls.getClassLoader(),
                        new Class<?>[] { cbCls },
                        (proxy, method, args) -> {
                            String mName = method.getName();
                            if ("onMessage".equals(mName) && args != null && args.length > 0 && args[0] != null) {
                                String rawChunk = String.valueOf(args[0]);
                                String chunk = rawChunk.indexOf('\u0000') >= 0
                                    ? rawChunk.replace("\u0000", "")
                                    : rawChunk;
                                String emitNow = null;
                                String replaceText = null;
                                boolean triggerRepAbort = false;
                                synchronized (acc) {
                                    if (lastLiteRtRepetitionAborted) {
                                        return null;
                                    }
                                    if (chunk.indexOf('\uFFFD') >= 0) {
                                        lastLiteRtUtf8Corrupted = true;
                                    }
                                    String delta;
                                    int curLen = acc.length();
                                    // Fast O(1) incremental path; also handles cumulative callbacks whose previous tail had a partial UTF-8 \uFFFD
                                    if (curLen > 0 && chunk.length() >= curLen && chunk.charAt(0) == acc.charAt(0)) {
                                        String cur = acc.toString();
                                        if (chunk.startsWith(cur)) {
                                            delta = chunk.substring(curLen);
                                            acc.setLength(0);
                                            acc.append(chunk);
                                        } else if (curLen > 1 && cur.charAt(curLen - 1) == '\uFFFD'
                                                && chunk.startsWith(cur.substring(0, curLen - 1))) {
                                            delta = chunk.substring(curLen - 1);
                                            acc.setLength(0);
                                            acc.append(chunk);
                                        } else {
                                            delta = chunk;
                                            acc.append(chunk);
                                        }
                                    } else {
                                        delta = chunk;
                                        acc.append(chunk);
                                    }
                                    int cutIdx = findPathologicalRepetitionCutIndex(acc);
                                    if (cutIdx >= 0) {
                                        lastLiteRtRepetitionAborted = true;
                                        String trimmedClean = sanitizeStreamUtf16(acc.substring(0, cutIdx))
                                            .replaceAll("[\\s,/·•]+$", "")
                                            .trim();
                                        acc.setLength(0);
                                        acc.append(trimmedClean);
                                        pendingEmit.setLength(0);
                                        replaceText = trimmedClean;
                                        triggerRepAbort = true;
                                    } else {
                                        String cleanDelta = delta.indexOf('\uFFFD') >= 0
                                            ? delta.replace("\uFFFD", "")
                                            : delta;
                                        if (!cleanDelta.isEmpty()) {
                                            pendingEmit.append(cleanDelta);
                                            long nowNs = System.nanoTime();
                                            if (lastEmitNs[0] == 0L || (nowNs - lastEmitNs[0]) >= EMIT_INTERVAL_NS) {
                                                String safeOut = drainSafeUtf16Chunk(pendingEmit, false);
                                                if (!safeOut.isEmpty()) {
                                                    emitNow = safeOut;
                                                    lastEmitNs[0] = nowNs;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (triggerRepAbort) {
                                    host.emitLiteRtReplace(requestId, replaceText != null ? replaceText : "");
                                    try { conv.cancelProcess(); } catch (Throwable ignored) {}
                                    latch.countDown();
                                } else if (emitNow != null && !emitNow.isEmpty()) {
                                    host.emitLiteRtDelta(requestId, emitNow);
                                }
                                return null;
                            }
                            if ("onDone".equals(mName) || "onComplete".equals(mName)) {
                                String flushRemaining = null;
                                synchronized (acc) {
                                    if (pendingEmit.length() > 0) {
                                        flushRemaining = drainSafeUtf16Chunk(pendingEmit, true);
                                    }
                                }
                                if (flushRemaining != null && !flushRemaining.isEmpty()) {
                                    host.emitLiteRtDelta(requestId, flushRemaining);
                                }
                                latch.countDown();
                                return null;
                            }
                            if ("onError".equals(mName)) {
                                if (args != null && args.length > 0 && args[0] instanceof Throwable) {
                                    errBox[0] = (Throwable) args[0];
                                } else if (args != null && args.length > 0) {
                                    errBox[0] = new RuntimeException(String.valueOf(args[0]));
                                }
                                latch.countDown();
                                return null;
                            }
                            if ("equals".equals(mName)) return proxy == (args != null && args.length > 0 ? args[0] : null);
                            if ("hashCode".equals(mName)) return System.identityHashCode(proxy);
                            if ("toString".equals(mName)) return "KoraLiteRtCallback";
                            return null;
                        }
                    );
                    if (usesRepOverload) {
                        asyncMethod.invoke(conv, payloadArg, cbProxy, Collections.emptyMap(), repPenaltyCfg);
                    } else {
                        asyncMethod.invoke(conv, payloadArg, cbProxy);
                    }
                    boolean finished = latch.await(300L, TimeUnit.SECONDS);
                    if (!finished) {
                        try { conv.cancelProcess(); } catch (Throwable ignored) {}
                        throw new RuntimeException("LiteRT-LM 스트리밍 응답 시간이 초과되었습니다.");
                    }
                    if (errBox[0] != null) {
                        if (errBox[0] instanceof Exception) throw (Exception) errBox[0];
                        throw new RuntimeException(errBox[0]);
                    }
                    String finalRaw = acc.toString();
                    if (finalRaw.indexOf('\uFFFD') >= 0) {
                        lastLiteRtUtf8Corrupted = true;
                    }
                    return sanitizeStreamUtf16(finalRaw).trim();
                }
            } catch (ClassNotFoundException ignored) {
                // SDK version does not expose MessageCallback; fall through to blocking call
            }
        }

        if (repPenaltyCfg != null) {
            try {
                Class<?> repPenaltyCls = Class.forName("com.google.ai.edge.litertlm.RepetitionPenaltyConfig");
                Object blockingArg = (contentsPayload != null) ? messagePayload : fallbackText;
                for (Method m : conv.getClass().getMethods()) {
                    if (!"sendMessage".equals(m.getName())) continue;
                    Class<?>[] pts = m.getParameterTypes();
                    if (pts.length == 3
                        && pts[0].isAssignableFrom(blockingArg.getClass())
                        && Map.class.isAssignableFrom(pts[1])
                        && pts[2].isAssignableFrom(repPenaltyCls)) {
                        Object reply = m.invoke(conv, blockingArg, Collections.emptyMap(), repPenaltyCfg);
                        String rawReply = reply != null ? String.valueOf(reply) : "";
                        if (rawReply.indexOf('\uFFFD') >= 0) {
                            lastLiteRtUtf8Corrupted = true;
                        }
                        return sanitizeStreamUtf16(rawReply).trim();
                    }
                }
            } catch (Throwable ignored) {
                // Fallback to single-arg sendMessage below
            }
        }

        if (contentsPayload != null) {
            try {
                for (Method m : conv.getClass().getMethods()) {
                    if (!"sendMessage".equals(m.getName())) continue;
                    Class<?>[] pts = m.getParameterTypes();
                    if (pts.length == 1 && pts[0].isAssignableFrom(messagePayload.getClass())) {
                        Object reply = m.invoke(conv, messagePayload);
                        String rawReply = reply != null ? String.valueOf(reply) : "";
                        if (rawReply.indexOf('\uFFFD') >= 0) lastLiteRtUtf8Corrupted = true;
                        return sanitizeStreamUtf16(rawReply).trim();
                    }
                }
                for (Method m : conv.getClass().getMethods()) {
                    if (!"sendMessage".equals(m.getName())) continue;
                    Class<?>[] pts = m.getParameterTypes();
                    if (pts.length == 1 && pts[0].isAssignableFrom(contentsPayload.getClass())) {
                        Object reply = m.invoke(conv, contentsPayload);
                        String rawReply = reply != null ? String.valueOf(reply) : "";
                        if (rawReply.indexOf('\uFFFD') >= 0) lastLiteRtUtf8Corrupted = true;
                        return sanitizeStreamUtf16(rawReply).trim();
                    }
                }
            } catch (Throwable ignored) {
                // Fallback to text prompt
            }
        }

        Message reply = conv.sendMessage(fallbackText);
        String rawReply = reply != null ? reply.toString() : "";
        if (rawReply.indexOf('\uFFFD') >= 0) {
            lastLiteRtUtf8Corrupted = true;
        }
        return sanitizeStreamUtf16(rawReply).trim();
    }

    private String executeLiteRtChatLocked(
        Engine eng,
        String systemInstruction,
        JSONArray rawList,
        double temperature,
        double topP,
        int topK,
        int seed,
        String requestId
    ) throws Exception {
        return executeLiteRtChatLocked(
            eng,
            systemInstruction,
            rawList,
            temperature,
            topP,
            topK,
            seed,
            1.10,
            0.0,
            0.0,
            128,
            requestId
        );
    }

    private String executeLiteRtChatLocked(
        Engine eng,
        String systemInstruction,
        JSONArray rawList,
        double temperature,
        double topP,
        int topK,
        int seed,
        double repeatPenalty,
        double presencePenalty,
        double frequencyPenalty,
        int repeatPenaltyRange,
        String requestId
    ) throws Exception {
        int count = rawList != null ? rawList.length() : 0;
        List<String> incomingPrefixFingerprints = new ArrayList<>(count);
        String lastUserText = "";
        JSONObject lastUserObj = null;

        int lastUserIdx = -1;
        for (int i = count - 1; i >= 0; i--) {
            JSONObject obj = rawList.optJSONObject(i);
            if (obj != null && "user".equalsIgnoreCase(obj.optString("role", ""))) {
                lastUserIdx = i;
                lastUserObj = obj;
                Object rawContent = obj.opt("content");
                lastUserText = extractOpenAiMessageText(rawContent).trim();
                if (lastUserText.isEmpty() && !(rawContent instanceof JSONArray)) {
                    lastUserText = obj.optString("content", "").trim();
                }
                break;
            }
        }

        StringBuilder foldedSystemNotes = new StringBuilder();
        StringBuilder trailingUserSysNotes = new StringBuilder();
        List<String> histRoles = new ArrayList<>(count);
        List<String> histTexts = new ArrayList<>(count);
        List<List<byte[]>> histImages = new ArrayList<>(count);
        List<Integer> histTokens = new ArrayList<>(count);

        for (int i = 0; i < count; i++) {
            if (i == lastUserIdx) continue;
            JSONObject obj = rawList.optJSONObject(i);
            if (obj == null) continue;
            String rawRole = obj.optString("role", "user").toLowerCase(Locale.ROOT);
            Object rawContent = obj.opt("content");
            String content = extractOpenAiMessageText(rawContent).trim();
            if (content.isEmpty() && !(rawContent instanceof JSONArray)) {
                content = obj.optString("content", "").trim();
            }
            if ("system".equals(rawRole) || "developer".equals(rawRole)) {
                if (!content.isEmpty()) {
                    if (lastUserIdx >= 0 && i > lastUserIdx) {
                        if (trailingUserSysNotes.length() > 0) trailingUserSysNotes.append("\n\n");
                        trailingUserSysNotes.append(content);
                    } else {
                        if (foldedSystemNotes.length() > 0) foldedSystemNotes.append("\n\n");
                        foldedSystemNotes.append(content);
                    }
                    incomingPrefixFingerprints.add(buildLiteRtRawMessageFingerprint("system", content, obj));
                }
                continue;
            }
            if (lastUserIdx >= 0 && i > lastUserIdx) {
                continue;
            }
            boolean hasImg = "user".equals(rawRole) && (
                (obj.optJSONArray("images") != null && obj.optJSONArray("images").length() > 0)
                || (rawContent instanceof JSONArray)
            );
            if (content.isEmpty() && !hasImg) continue;

            incomingPrefixFingerprints.add(buildLiteRtRawMessageFingerprint(rawRole, content, obj));
            String normRole = ("assistant".equals(rawRole) || "model".equals(rawRole)) ? "model" : "user";
            List<byte[]> msgImages = "user".equals(normRole) ? extractMessageImages(obj) : Collections.emptyList();
            int msgTok = estimateLiteRtTokens(content) + (msgImages.size() * 256);

            if (!histRoles.isEmpty() && histRoles.get(histRoles.size() - 1).equals(normRole)) {
                int lastHistIdx = histRoles.size() - 1;
                String prevTxt = histTexts.get(lastHistIdx);
                String combined = (!prevTxt.isEmpty() && !content.isEmpty())
                    ? (prevTxt + "\n\n" + content)
                    : (prevTxt.isEmpty() ? content : prevTxt);
                histTexts.set(lastHistIdx, combined);
                if (!msgImages.isEmpty()) {
                    List<byte[]> mergedImgs = new ArrayList<>(histImages.get(lastHistIdx));
                    mergedImgs.addAll(msgImages);
                    histImages.set(lastHistIdx, mergedImgs);
                }
                histTokens.set(lastHistIdx, histTokens.get(lastHistIdx) + msgTok);
            } else {
                histRoles.add(normRole);
                histTexts.add(content);
                histImages.add(msgImages);
                histTokens.add(msgTok);
            }
        }

        if (lastUserText.isEmpty()) {
            boolean lastHasImg = lastUserObj != null && !extractMessageImages(lastUserObj).isEmpty();
            lastUserText = lastHasImg ? "첨부된 이미지를 설명해 주세요." : "계속 이어서 대답해 주세요.";
        }
        if (trailingUserSysNotes.length() > 0) {
            lastUserText = trailingUserSysNotes.toString() + "\n\n" + lastUserText;
        }

        List<byte[]> lastUserImages = lastUserObj != null ? extractMessageImages(lastUserObj) : Collections.emptyList();
        if (!histRoles.isEmpty() && "user".equals(histRoles.get(histRoles.size() - 1))) {
            int tailIdx = histRoles.size() - 1;
            String prevUserTxt = histTexts.remove(tailIdx);
            List<byte[]> prevUserImgs = histImages.remove(tailIdx);
            histRoles.remove(tailIdx);
            histTokens.remove(tailIdx);
            if (!prevUserTxt.isEmpty()) {
                lastUserText = prevUserTxt + "\n\n" + lastUserText;
            }
            if (!prevUserImgs.isEmpty()) {
                List<byte[]> mergedLastImgs = new ArrayList<>(prevUserImgs);
                mergedLastImgs.addAll(lastUserImages);
                lastUserImages = mergedLastImgs;
            }
        }

        String baseSys = systemInstruction != null ? systemInstruction.trim() : "";
        String trimmedSys = foldedSystemNotes.length() > 0
            ? (baseSys.isEmpty() ? foldedSystemNotes.toString() : (baseSys + "\n\n" + foldedSystemNotes.toString()))
            : baseSys;
        String samplerKey = topK + "|" + topP + "|" + temperature + "|"
            + (seed >= 0 ? seed : -1) + "|"
            + repeatPenalty + "|" + presencePenalty + "|" + frequencyPenalty + "|" + repeatPenaltyRange + "|"
            + liteRtSpeculativeEnabled;

        boolean canReuse = false;
        if (cachedLiteRtConversation != null
            && cachedLiteRtEngineRef == eng
            && Objects.equals(cachedLiteRtSystemPrompt, trimmedSys)
            && Objects.equals(cachedLiteRtSamplerKey, samplerKey)
            && cachedLiteRtTranscript != null
            && incomingPrefixFingerprints.size() == cachedLiteRtTranscript.size()) {
            boolean alive = false;
            try {
                alive = cachedLiteRtConversation.isAlive();
            } catch (Throwable ignored) {
                alive = false;
            }
            if (alive) {
                boolean matches = matchesLiteRtCachedTranscript(
                    incomingPrefixFingerprints,
                    cachedLiteRtTranscript,
                    cachedLiteRtLastAltAssistantFp,
                    cachedLiteRtLastAltUserFp
                );
                if (matches && liteRtLoadedMaxTokens > 0) {
                    try {
                        int usedTokens = cachedLiteRtConversation.getTokenCount();
                        int estIncoming = estimateLiteRtTokens(lastUserText) + (lastUserImages.size() * 256);
                        if (!hasLiteRtReuseTokenHeadroom(liteRtLoadedMaxTokens, usedTokens, estIncoming)) {
                            matches = false;
                        }
                    } catch (Throwable ignored) {
                        // Ignore if token count query is unsupported
                    }
                }
                canReuse = matches;
            }
        }

        String rawUserFp = buildLiteRtRawMessageFingerprint("user", lastUserText, lastUserObj);
        String strippedUser = stripLiteRtTurnContext(lastUserText);
        String cleanUserFp = (!strippedUser.isEmpty() && !strippedUser.equals(lastUserText))
            ? buildLiteRtRawMessageFingerprint("user", strippedUser, lastUserObj)
            : rawUserFp;
        String replyText;
        Conversation targetConv;
        if (canReuse) {
            targetConv = cachedLiteRtConversation;
        } else {
            closeCachedLiteRtConversationLocked();
            List<Message> initialMessages = new ArrayList<>(histRoles.size());
            List<Integer> initialMsgTokens = new ArrayList<>(histRoles.size());
            int totalHistoryTokens = 0;
            for (int h = 0; h < histRoles.size(); h++) {
                String role = histRoles.get(h);
                String content = histTexts.get(h);
                List<byte[]> msgImages = histImages.get(h);
                int msgTok = histTokens.get(h);
                totalHistoryTokens += msgTok;
                initialMsgTokens.add(msgTok);
                if ("model".equals(role)) {
                    initialMessages.add(Message.Companion.model(content));
                } else {
                    initialMessages.add(buildLiteRtUserMessage(content, msgImages));
                }
            }
            String effectiveSys = trimmedSys;
            if (liteRtLoadedMaxTokens > 0) {
                int maxInputBudget = liteRtLoadedMaxTokens <= 4096
                    ? Math.min(2300, Math.max(512, (int) (liteRtLoadedMaxTokens * 0.56)))
                    : Math.max(512, (int) (liteRtLoadedMaxTokens * 0.68));
                int lastTurnTokens = estimateLiteRtTokens(lastUserText) + (lastUserImages.size() * 256);
                int sysTokens = estimateLiteRtTokens(effectiveSys);
                while (!initialMessages.isEmpty() && (sysTokens + totalHistoryTokens + lastTurnTokens) > maxInputBudget) {
                    initialMessages.remove(0);
                    totalHistoryTokens -= initialMsgTokens.remove(0);
                }
                if ((sysTokens + lastTurnTokens) > maxInputBudget && effectiveSys.length() > 200) {
                    int allowedSysTok = Math.max(128, maxInputBudget - lastTurnTokens);
                    int ruleIdx = -1;
                    String[] ruleMarkers = new String[] {
                        "[출력 형식 및 문체 규칙]",
                        "[출력 형식]",
                        "[사용자(USER) 사칭",
                        "[USER 사칭 방지]",
                        "[USER 사칭 금지]"
                    };
                    for (String marker : ruleMarkers) {
                        int idx = effectiveSys.indexOf(marker);
                        if (idx >= 0 && (ruleIdx < 0 || idx < ruleIdx)) {
                            ruleIdx = idx;
                        }
                    }
                    if (ruleIdx > 0) {
                        String bodyPart = effectiveSys.substring(0, ruleIdx).trim();
                        String ruleTail = effectiveSys.substring(ruleIdx).trim();
                        int ruleTok = estimateLiteRtTokens(ruleTail);
                        if (ruleTok < allowedSysTok - 64 && !bodyPart.isEmpty()) {
                            int allowedBodyTok = Math.max(64, allowedSysTok - ruleTok);
                            int bodyTok = Math.max(1, estimateLiteRtTokens(bodyPart));
                            int keepBodyChars = Math.max(80, (int) ((bodyPart.length() * (double) allowedBodyTok) / bodyTok));
                            if (keepBodyChars < bodyPart.length()) {
                                bodyPart = bodyPart.substring(0, keepBodyChars).trim();
                            }
                            effectiveSys = bodyPart.isEmpty() ? ruleTail : (bodyPart + "\n\n" + ruleTail);
                        } else {
                            int keepChars = Math.max(160, (int) ((effectiveSys.length() * (double) allowedSysTok) / Math.max(1, sysTokens)));
                            if (keepChars < effectiveSys.length()) {
                                effectiveSys = effectiveSys.substring(0, keepChars).trim();
                            }
                        }
                    } else {
                        int keepChars = Math.max(160, (int) ((effectiveSys.length() * (double) allowedSysTok) / Math.max(1, sysTokens)));
                        if (keepChars < effectiveSys.length()) {
                            effectiveSys = effectiveSys.substring(0, keepChars).trim();
                        }
                    }
                }
            }
            Contents sysContents = !effectiveSys.isEmpty() ? Contents.Companion.of(effectiveSys) : null;
            int resolvedSeed = seed >= 0 ? seed : (int) (System.currentTimeMillis() & 0x7fffffff);
            SamplerConfig sampler = new SamplerConfig(topK, topP, temperature, resolvedSeed);
            ConversationConfig convConfig = createLiteRtConversationConfig(
                sysContents,
                initialMessages,
                sampler,
                liteRtSpeculativeEnabled
            );
            targetConv = eng.createConversation(convConfig);
        }

        Object repPenaltyCfg = buildLiteRtRepetitionPenaltyConfig(
            repeatPenalty,
            presencePenalty,
            frequencyPenalty,
            repeatPenaltyRange
        );
        liteRtCancelRequested = false;
        activeLiteRtConversation = targetConv;
        try {
            replyText = sendLiteRtConversation(targetConv, lastUserText, lastUserImages, requestId, repPenaltyCfg);
            if (liteRtCancelRequested) {
                activeLiteRtConversation = null;
                cachedLiteRtConversation = targetConv;
                closeCachedLiteRtConversationLocked();
                throw new RuntimeException("LiteRT-LM 생성이 취소되었습니다.");
            }
            if (lastLiteRtRepetitionAborted
                || lastLiteRtUtf8Corrupted
                || (replyText != null && replyText.indexOf('\uFFFD') >= 0)) {
                // Never reuse KV cache if generation hit a repetition collapse or UTF-8 corruption
                activeLiteRtConversation = null;
                cachedLiteRtConversation = targetConv;
                closeCachedLiteRtConversationLocked();
                return sanitizeStreamUtf16(replyText).trim();
            }
            List<String> nextTranscript = new ArrayList<>(incomingPrefixFingerprints.size() + 2);
            nextTranscript.addAll(incomingPrefixFingerprints);
            nextTranscript.add(cleanUserFp);
            nextTranscript.add(buildLiteRtRawMessageFingerprint("assistant", replyText, null));
            String strippedReply = stripLiteRtThinkingTags(replyText);
            String altAssistantFp = !strippedReply.equals(replyText)
                ? buildLiteRtRawMessageFingerprint("assistant", strippedReply, null)
                : null;
            String altUserFp = !cleanUserFp.equals(rawUserFp) ? rawUserFp : null;
            cachedLiteRtConversation = targetConv;
            cachedLiteRtEngineRef = eng;
            cachedLiteRtSystemPrompt = trimmedSys;
            cachedLiteRtSamplerKey = samplerKey;
            cachedLiteRtTranscript = nextTranscript;
            cachedLiteRtLastAltAssistantFp = altAssistantFp;
            cachedLiteRtLastAltUserFp = altUserFp;
            return replyText;
        } catch (Throwable t) {
            activeLiteRtConversation = null;
            cachedLiteRtConversation = targetConv;
            closeCachedLiteRtConversationLocked();
            if (t instanceof Exception) throw (Exception) t;
            throw new RuntimeException(t);
        } finally {
            activeLiteRtConversation = null;
        }
    }

    private String runLiteRtInferenceBlocking(
        String systemInstruction,
        JSONArray rawList,
        double temperature,
        double topP,
        int topK,
        int seed,
        double repeatPenalty,
        double presencePenalty,
        double frequencyPenalty,
        int repeatPenaltyRange
    ) throws Exception {
        synchronized (liteRtLock) {
            Engine eng = liteRtEngine;
            if (eng == null || !eng.isInitialized()) {
                throw new IllegalStateException("로드된 LiteRT-LM 모델이 없습니다. 먼저 .litertlm 모델을 선택해 실행하세요.");
            }
            return executeLiteRtChatLocked(
                eng,
                systemInstruction,
                rawList,
                temperature,
                topP,
                topK,
                seed,
                repeatPenalty,
                presencePenalty,
                frequencyPenalty,
                repeatPenaltyRange,
                ""
            );
        }
    }

}
