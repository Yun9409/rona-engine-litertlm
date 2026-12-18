package com.korastudio.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.media.MediaMetadataRetriever;

import com.google.ai.edge.litertlm.ActivationDataType;
import com.google.ai.edge.litertlm.Backend;
import com.google.ai.edge.litertlm.EmbeddingEngine;
import com.google.ai.edge.litertlm.EmbeddingEngineConfig;
import com.google.ai.edge.litertlm.EmbeddingOptions;
import com.google.ai.edge.litertlm.EmbeddingResponse;
import com.google.ai.edge.litertlm.InputData;
import com.google.ai.edge.litertlm.ModelInfo;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * On-device multimodal EmbeddingGemma 2 (.litertlm) runtime built on LiteRT-LM EmbeddingEngine.
 *
 * Precision policy:
 * - Strictly enforces bfloat16 or float32 activations ONLY.
 * - float16 / fp16 is explicitly rejected to preserve EmbeddingGemma 2 numerical stability.
 *
 * Lifecycle policy:
 * - Never auto-loads at app startup; initializes lazily only on explicit user search requests.
 * - Releases native memory cleanly via unload().
 */
public final class KoraEmbeddingGemmaEngine {
    public static final String PRECISION_BFLOAT16 = "bfloat16";
    public static final String PRECISION_FLOAT32 = "float32";

    public interface HostBridge {
        Context getContext();
        void onBeforeEmbeddingLoad(long estimatedModelBytes);
    }

    public static final class ModelCandidate {
        public final String name;
        public final String path;
        public final long sizeBytes;

        public ModelCandidate(String name, String path, long sizeBytes) {
            this.name = name;
            this.path = path;
            this.sizeBytes = sizeBytes;
        }
    }

    public static final class ImageSearchItem {
        public final String id;
        public final String filePath;
        public final String caption;

        public ImageSearchItem(String id, String filePath, String caption) {
            this.id = id;
            this.filePath = filePath;
            this.caption = caption;
        }
    }

    public static final class SearchHit {
        public final String id;
        public final double score;
        public final long timestampMs;
        public final String source;
        public final String snippet;

        public SearchHit(String id, double score, long timestampMs, String source, String snippet) {
            this.id = id;
            this.score = score;
            this.timestampMs = timestampMs;
            this.source = source;
            this.snippet = snippet;
        }
    }

    private static final class CachedFrameVector {
        final long timestampMs;
        final float[] vector;

        CachedFrameVector(long timestampMs, float[] vector) {
            this.timestampMs = timestampMs;
            this.vector = vector;
        }
    }

    private static final int VECTOR_CACHE_MAGIC = 0x52454732; // "REG2"
    private static final int SCENE_CACHE_MAGIC = 0x52534332; // "RSC2"

    private final HostBridge host;
    private final Object lock = new Object();
    private volatile EmbeddingEngine engine = null;
    private volatile String loadedModelPath = "";
    private volatile String loadedModelName = "";
    private volatile String activeBackend = "";
    private volatile String activePrecision = PRECISION_FLOAT32;

    public KoraEmbeddingGemmaEngine(HostBridge host) {
        this.host = host;
    }

    public boolean isLoaded() {
        EmbeddingEngine eng = engine;
        return eng != null && eng.isInitialized();
    }

    public String getLoadedModelName() {
        return loadedModelName;
    }

    public String getLoadedModelPath() {
        return loadedModelPath;
    }

    public String getActiveBackend() {
        return activeBackend;
    }

    public String getActivePrecision() {
        return activePrecision;
    }

    /**
     * Validates requested precision and rejects float16 unconditionally.
     * Uses BFLOAT16 if supported by the LiteRT-LM runtime enum, otherwise strictly FLOAT32.
     */
    public static ActivationDataType resolveStrictActivationType(String requestedPrecision) {
        String norm = requestedPrecision != null ? requestedPrecision.trim().toLowerCase(Locale.ROOT) : "";
        if ("float16".equals(norm) || "fp16".equals(norm) || "f16".equals(norm) || "half".equals(norm)) {
            throw new IllegalArgumentException("EmbeddingGemma 2는 bfloat16 또는 float32만 지원합니다.");
        }
        if (!norm.isEmpty() && !PRECISION_BFLOAT16.equals(norm) && !PRECISION_FLOAT32.equals(norm) && !"auto".equals(norm)) {
            throw new IllegalArgumentException("지원하지 않는 정밀도입니다: " + requestedPrecision);
        }
        if (PRECISION_BFLOAT16.equals(norm) || "auto".equals(norm) || norm.isEmpty()) {
            try {
                // Use BFLOAT16 when exposed by newer LiteRT-LM builds; otherwise strictly FLOAT32.
                return ActivationDataType.valueOf("BFLOAT16");
            } catch (IllegalArgumentException ignored) {
                return ActivationDataType.FLOAT32;
            }
        }
        return ActivationDataType.FLOAT32;
    }

    public static String describeActivationPrecision(ActivationDataType type) {
        if (type == null) return PRECISION_FLOAT32;
        if ("BFLOAT16".equalsIgnoreCase(type.name())) {
            return PRECISION_BFLOAT16;
        }
        if (type == ActivationDataType.FLOAT16) {
            throw new IllegalStateException("EmbeddingGemma 2에 float16이 설정될 수 없습니다.");
        }
        return PRECISION_FLOAT32;
    }

    public static List<ModelCandidate> discoverEmbeddingModels(File[] roots) {
        List<ModelCandidate> out = new ArrayList<>();
        if (roots == null) return out;
        for (File root : roots) {
            if (root == null || !root.isDirectory()) continue;
            scanDirRecursive(root, 0, out);
        }
        Collections.sort(out, (a, b) -> {
            int sa = scoreEmbeddingModelName(a.name);
            int sb = scoreEmbeddingModelName(b.name);
            if (sa != sb) return Integer.compare(sb, sa);
            return a.name.compareToIgnoreCase(b.name);
        });
        return out;
    }

    private static void scanDirRecursive(File dir, int depth, List<ModelCandidate> out) {
        if (dir == null || !dir.isDirectory() || depth > 3) return;
        File[] files = dir.listFiles();
        if (files == null) return;
        for (File f : files) {
            if (f.isDirectory() && !f.getName().startsWith(".")) {
                scanDirRecursive(f, depth + 1, out);
                continue;
            }
            if (!f.isFile() || !f.canRead()) continue;
            String lower = f.getName().toLowerCase(Locale.ROOT);
            if (!lower.endsWith(".litertlm") && !lower.endsWith(".task")) continue;
            if (isEmbeddingGemmaCandidate(f)) {
                out.add(new ModelCandidate(f.getName(), f.getAbsolutePath(), f.length()));
            }
        }
    }

    private static boolean isEmbeddingGemmaCandidate(File f) {
        String lower = f.getName().toLowerCase(Locale.ROOT);
        if (lower.contains("embeddinggemma") || lower.contains("embedding-gemma") || lower.contains("embedding_gemma")) {
            return true;
        }
        if (lower.contains("embed")) {
            return true;
        }
        try (ModelInfo info = ModelInfo.from(f.getAbsolutePath())) {
            if (info instanceof ModelInfo.Embedding) {
                return true;
            }
        } catch (Throwable ignored) {}
        return false;
    }

    private static int scoreEmbeddingModelName(String name) {
        String lower = name != null ? name.toLowerCase(Locale.ROOT) : "";
        int score = 0;
        if (lower.contains("embeddinggemma-2") || lower.contains("embeddinggemma2") || lower.contains("embedding-gemma-2")) {
            score += 100;
        } else if (lower.contains("embeddinggemma")) {
            score += 70;
        }
        if (lower.contains("bf16") || lower.contains("bfloat16")) score += 20;
        if (lower.contains("fp32") || lower.contains("float32")) score += 15;
        if (lower.contains("740m")) score += 10;
        return score;
    }

    public boolean unload() {
        synchronized (lock) {
            EmbeddingEngine prev = engine;
            engine = null;
            loadedModelPath = "";
            loadedModelName = "";
            activeBackend = "";
            if (prev != null) {
                try {
                    prev.close();
                } catch (Throwable ignored) {}
                return true;
            }
            return false;
        }
    }

    public void ensureLoaded(File modelFile, String preferredBackend, String requestedPrecision) throws Exception {
        if (modelFile == null || !modelFile.isFile() || !modelFile.canRead()) {
            throw new IllegalArgumentException("임베딩 모델 파일을 찾을 수 없습니다.");
        }
        final ActivationDataType actType = resolveStrictActivationType(requestedPrecision);
        final String resolvedPrecLabel = describeActivationPrecision(actType);
        final String targetPath = modelFile.getAbsolutePath();

        synchronized (lock) {
            if (engine != null && engine.isInitialized()
                && targetPath.equals(loadedModelPath)
                && resolvedPrecLabel.equals(activePrecision)) {
                return;
            }
            unload();
            if (host != null) {
                host.onBeforeEmbeddingLoad(modelFile.length());
            }

            Context ctx = host != null ? host.getContext() : null;
            File cacheDir = ctx != null ? new File(ctx.getCacheDir(), "litert_embed_cache") : null;
            if (cacheDir != null && !cacheDir.exists()) {
                //noinspection ResultOfMethodCallIgnored
                cacheDir.mkdirs();
            }
            String cacheDirPath = cacheDir != null ? cacheDir.getAbsolutePath() : null;
            boolean preferCpu = "cpu".equalsIgnoreCase(preferredBackend);

            Throwable gpuErr = null;
            EmbeddingEngine loaded = null;
            String usedBackend = "cpu";

            if (!preferCpu) {
                try {
                    EmbeddingEngineConfig gpuCfg = new EmbeddingEngineConfig(
                        targetPath,
                        new Backend.GPU(),
                        new Backend.GPU(),
                        null,
                        cacheDirPath,
                        null,
                        2048,
                        256,
                        actType
                    );
                    EmbeddingEngine cand = new EmbeddingEngine(gpuCfg);
                    cand.initialize();
                    loaded = cand;
                    usedBackend = "gpu";
                } catch (Throwable e) {
                    gpuErr = e;
                }
            }

            if (loaded == null) {
                try {
                    EmbeddingEngineConfig cpuCfg = new EmbeddingEngineConfig(
                        targetPath,
                        new Backend.CPU(),
                        new Backend.CPU(),
                        null,
                        cacheDirPath,
                        null,
                        2048,
                        256,
                        actType
                    );
                    EmbeddingEngine cand = new EmbeddingEngine(cpuCfg);
                    cand.initialize();
                    loaded = cand;
                    usedBackend = "cpu";
                } catch (Throwable cpuErr) {
                    String msg = cpuErr.getMessage() != null ? cpuErr.getMessage() : cpuErr.getClass().getSimpleName();
                    if (gpuErr != null && gpuErr.getMessage() != null) {
                        msg = msg + " (GPU: " + gpuErr.getMessage() + ")";
                    }
                    throw new IllegalStateException("임베딩 엔진을 시작하지 못했습니다: " + msg, cpuErr);
                }
            }

            this.engine = loaded;
            this.loadedModelPath = targetPath;
            this.loadedModelName = modelFile.getName();
            this.activeBackend = usedBackend;
            this.activePrecision = resolvedPrecLabel;
        }
    }

    public float[] embedText(String rawText, boolean isQuery) {
        String clean = rawText != null ? rawText.trim() : "";
        if (clean.isEmpty()) return new float[0];
        String formatted = isQuery
            ? ("task: search result | query: " + clean)
            : ("title: none | text: " + clean);
        synchronized (lock) {
            EmbeddingEngine eng = engine;
            if (eng == null || !eng.isInitialized()) {
                throw new IllegalStateException("임베딩 모델이 로드되지 않았습니다.");
            }
            EmbeddingOptions opts = new EmbeddingOptions(true, true, null, null);
            EmbeddingResponse resp = eng.computeEmbedding(
                Collections.singletonList(new InputData.Text(formatted)),
                opts
            );
            return normalizeL2(resp != null ? resp.getEmbedding() : null);
        }
    }

    public float[] embedImageBytes(byte[] rawBytes) {
        if (rawBytes == null || rawBytes.length == 0) return new float[0];
        byte[] jpeg = downscaleToJpegBytes(rawBytes, 512, 88);
        if (jpeg == null || jpeg.length == 0) return new float[0];
        synchronized (lock) {
            EmbeddingEngine eng = engine;
            if (eng == null || !eng.isInitialized()) {
                throw new IllegalStateException("임베딩 모델이 로드되지 않았습니다.");
            }
            EmbeddingOptions opts = new EmbeddingOptions(true, true, null, 256);
            EmbeddingResponse resp = eng.computeEmbedding(
                Collections.singletonList(new InputData.Image(jpeg)),
                opts
            );
            return normalizeL2(resp != null ? resp.getEmbedding() : null);
        }
    }

    public float[] embedImageFile(File imgFile) {
        if (imgFile == null || !imgFile.isFile() || !imgFile.canRead()) return new float[0];
        byte[] jpeg = decodeFileToJpegBytes(imgFile, 512, 88);
        if (jpeg == null || jpeg.length == 0) return new float[0];
        synchronized (lock) {
            EmbeddingEngine eng = engine;
            if (eng == null || !eng.isInitialized()) {
                throw new IllegalStateException("임베딩 모델이 로드되지 않았습니다.");
            }
            EmbeddingOptions opts = new EmbeddingOptions(true, true, null, 256);
            EmbeddingResponse resp = eng.computeEmbedding(
                Collections.singletonList(new InputData.Image(jpeg)),
                opts
            );
            return normalizeL2(resp != null ? resp.getEmbedding() : null);
        }
    }

    public List<SearchHit> searchImages(
        File modelFile,
        String query,
        List<ImageSearchItem> items,
        int topK,
        String requestedPrecision
    ) throws Exception {
        if (query == null || query.trim().isEmpty() || items == null || items.isEmpty()) {
            return Collections.emptyList();
        }
        ensureLoaded(modelFile, "gpu", requestedPrecision);
        float[] queryVec = embedText(query, true);
        if (queryVec.length == 0) return Collections.emptyList();

        Context ctx = host != null ? host.getContext() : null;
        File cacheRoot = ctx != null ? new File(ctx.getCacheDir(), "rona_embed_gallery") : null;
        if (cacheRoot != null && !cacheRoot.exists()) {
            //noinspection ResultOfMethodCallIgnored
            cacheRoot.mkdirs();
        }

        List<SearchHit> hits = new ArrayList<>();
        for (ImageSearchItem item : items) {
            if (item == null || item.id == null || item.id.isEmpty()) continue;
            float[] vec = null;
            String source = "image";
            File imgFile = (item.filePath != null && !item.filePath.isEmpty()) ? new File(item.filePath) : null;
            if (imgFile != null && imgFile.isFile() && imgFile.canRead()) {
                String cacheKey = sha256Hex(loadedModelName + "|" + activePrecision + "|" + imgFile.getAbsolutePath() + "|" + imgFile.length() + "|" + imgFile.lastModified());
                File cacheFile = cacheRoot != null ? new File(cacheRoot, cacheKey + ".vec") : null;
                vec = readCachedVector(cacheFile);
                if (vec == null || vec.length != queryVec.length) {
                    vec = embedImageFile(imgFile);
                    if (vec.length > 0 && cacheFile != null) {
                        writeCachedVector(cacheFile, vec);
                    }
                }
            } else if (item.caption != null && !item.caption.trim().isEmpty()) {
                source = "caption";
                String cacheKey = sha256Hex(loadedModelName + "|" + activePrecision + "|cap|" + item.id + "|" + item.caption);
                File cacheFile = cacheRoot != null ? new File(cacheRoot, cacheKey + ".vec") : null;
                vec = readCachedVector(cacheFile);
                if (vec == null || vec.length != queryVec.length) {
                    vec = embedText(item.caption, false);
                    if (vec.length > 0 && cacheFile != null) {
                        writeCachedVector(cacheFile, vec);
                    }
                }
            }
            if (vec != null && vec.length == queryVec.length) {
                double sim = dotProduct(queryVec, vec);
                if (sim >= 0.18) {
                    hits.add(new SearchHit(item.id, sim, 0L, source, ""));
                }
            }
        }

        Collections.sort(hits, (a, b) -> Double.compare(b.score, a.score));
        int limit = topK > 0 ? Math.min(topK, hits.size()) : hits.size();
        return hits.subList(0, limit);
    }

    public List<SearchHit> searchVideoScenes(
        File modelFile,
        File videoFile,
        File koSrtFile,
        String query,
        int maxFrames,
        int topK,
        String requestedPrecision
    ) throws Exception {
        if (videoFile == null || !videoFile.isFile() || query == null || query.trim().isEmpty()) {
            return Collections.emptyList();
        }
        String cleanQuery = query.trim();
        String lowerQuery = cleanQuery.toLowerCase(Locale.ROOT);
        List<SearchHit> combined = new ArrayList<>();

        // 1. Optional .ko.srt cue matching (instant lexical match even if model unavailable)
        if (koSrtFile != null && koSrtFile.isFile() && koSrtFile.canRead()) {
            List<SearchHit> srtHits = searchSrtFileLexical(koSrtFile, lowerQuery);
            combined.addAll(srtHits);
        }

        // 2. Multimodal visual scene search with EmbeddingGemma 2 (bfloat16 / float32 only)
        if (modelFile != null && modelFile.isFile()) {
            ensureLoaded(modelFile, "gpu", requestedPrecision);
            float[] queryVec = embedText(cleanQuery, true);
            if (queryVec.length > 0) {
                Context ctx = host != null ? host.getContext() : null;
                File cacheRoot = ctx != null ? new File(ctx.getCacheDir(), "rona_embed_scenes") : null;
                if (cacheRoot != null && !cacheRoot.exists()) {
                    //noinspection ResultOfMethodCallIgnored
                    cacheRoot.mkdirs();
                }
                int frameLimit = Math.max(4, Math.min(32, maxFrames > 0 ? maxFrames : 18));
                String cacheKey = sha256Hex(
                    loadedModelName + "|" + activePrecision + "|" + videoFile.getAbsolutePath()
                        + "|" + videoFile.length() + "|" + videoFile.lastModified() + "|f=" + frameLimit
                );
                File cacheFile = cacheRoot != null ? new File(cacheRoot, cacheKey + ".scn") : null;
                List<CachedFrameVector> frameVectors = readCachedSceneVectors(cacheFile, queryVec.length);
                if (frameVectors == null || frameVectors.isEmpty()) {
                    frameVectors = extractAndEmbedVideoFrames(videoFile, frameLimit);
                    if (!frameVectors.isEmpty() && cacheFile != null) {
                        writeCachedSceneVectors(cacheFile, frameVectors);
                    }
                }
                for (CachedFrameVector fv : frameVectors) {
                    if (fv.vector == null || fv.vector.length != queryVec.length) continue;
                    double sim = dotProduct(queryVec, fv.vector);
                    if (sim >= 0.16) {
                        combined.add(new SearchHit(
                            "scene_" + fv.timestampMs,
                            sim,
                            fv.timestampMs,
                            "visual",
                            formatTimestamp(fv.timestampMs)
                        ));
                    }
                }
            }
        }

        // Deduplicate scenes within 3 seconds of each other, keeping highest score
        Collections.sort(combined, (a, b) -> Double.compare(b.score, a.score));
        List<SearchHit> deduped = new ArrayList<>();
        for (SearchHit hit : combined) {
            boolean near = false;
            for (SearchHit kept : deduped) {
                if (Math.abs(kept.timestampMs - hit.timestampMs) <= 3000L) {
                    near = true;
                    break;
                }
            }
            if (!near) deduped.add(hit);
            if (deduped.size() >= (topK > 0 ? topK : 12)) break;
        }
        return deduped;
    }

    private List<CachedFrameVector> extractAndEmbedVideoFrames(File videoFile, int maxFrames) {
        List<CachedFrameVector> out = new ArrayList<>();
        MediaMetadataRetriever mmr = new MediaMetadataRetriever();
        try {
            mmr.setDataSource(videoFile.getAbsolutePath());
            String durStr = mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION);
            long durationMs = 0L;
            if (durStr != null) {
                try { durationMs = Long.parseLong(durStr.trim()); } catch (NumberFormatException ignored) {}
            }
            if (durationMs <= 0L) return out;
            long stepMs = Math.max(2000L, durationMs / (maxFrames + 1));
            for (long posMs = stepMs / 2; posMs < durationMs && out.size() < maxFrames; posMs += stepMs) {
                Bitmap bmp = null;
                try {
                    bmp = mmr.getFrameAtTime(posMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC);
                    if (bmp == null) continue;
                    byte[] jpeg = bitmapToJpegBytes(bmp, 384, 82);
                    if (jpeg != null && jpeg.length > 0) {
                        float[] vec = embedImageBytes(jpeg);
                        if (vec.length > 0) {
                            out.add(new CachedFrameVector(posMs, vec));
                        }
                    }
                } catch (Throwable ignored) {
                } finally {
                    if (bmp != null && !bmp.isRecycled()) {
                        bmp.recycle();
                    }
                }
            }
        } catch (Throwable ignored) {
        } finally {
            try { mmr.release(); } catch (Throwable ignored) {}
        }
        return out;
    }

    private static List<SearchHit> searchSrtFileLexical(File srtFile, String lowerQuery) {
        List<SearchHit> out = new ArrayList<>();
        if (srtFile == null || !srtFile.isFile() || lowerQuery == null || lowerQuery.isEmpty()) return out;
        String[] tokens = lowerQuery.split("\\s+");
        try (BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(srtFile), StandardCharsets.UTF_8))) {
            String line;
            long curStartMs = -1L;
            StringBuilder textSb = new StringBuilder();
            while ((line = br.readLine()) != null) {
                String t = line.trim();
                if (t.isEmpty()) {
                    if (curStartMs >= 0L && textSb.length() > 0) {
                        matchSrtCue(curStartMs, textSb.toString().trim(), lowerQuery, tokens, out);
                    }
                    curStartMs = -1L;
                    textSb.setLength(0);
                    continue;
                }
                if (t.contains("-->")) {
                    String[] parts = t.split("-->");
                    if (parts.length >= 1) {
                        curStartMs = parseSrtTimeMs(parts[0].trim());
                    }
                    continue;
                }
                if (curStartMs >= 0L) {
                    if (textSb.length() > 0) textSb.append(' ');
                    textSb.append(t);
                }
            }
            if (curStartMs >= 0L && textSb.length() > 0) {
                matchSrtCue(curStartMs, textSb.toString().trim(), lowerQuery, tokens, out);
            }
        } catch (Throwable ignored) {}
        return out;
    }

    private static void matchSrtCue(long startMs, String text, String lowerQuery, String[] tokens, List<SearchHit> out) {
        String lower = text.toLowerCase(Locale.ROOT);
        double score = 0.0;
        if (lower.contains(lowerQuery)) {
            score = 0.92;
        } else {
            int matched = 0;
            int valid = 0;
            for (String tok : tokens) {
                if (tok.isEmpty()) continue;
                valid++;
                if (lower.contains(tok)) matched++;
            }
            if (valid > 0 && matched > 0) {
                score = 0.45 + 0.35 * ((double) matched / (double) valid);
            }
        }
        if (score >= 0.45) {
            out.add(new SearchHit("srt_" + startMs, score, startMs, "subtitle", text));
        }
    }

    private static long parseSrtTimeMs(String raw) {
        if (raw == null) return -1L;
        String clean = raw.replace(',', '.');
        String[] hms = clean.split(":");
        if (hms.length != 3) return -1L;
        try {
            long h = Long.parseLong(hms[0].trim());
            long m = Long.parseLong(hms[1].trim());
            double s = Double.parseDouble(hms[2].trim());
            return (h * 3600L + m * 60L) * 1000L + Math.round(s * 1000.0);
        } catch (Throwable ignored) {
            return -1L;
        }
    }

    private static String formatTimestamp(long ms) {
        long sec = Math.max(0L, ms / 1000L);
        long h = sec / 3600L;
        long m = (sec % 3600L) / 60L;
        long s = sec % 60L;
        if (h > 0L) {
            return String.format(Locale.US, "%d:%02d:%02d", h, m, s);
        }
        return String.format(Locale.US, "%02d:%02d", m, s);
    }

    private static float[] normalizeL2(float[] v) {
        if (v == null || v.length == 0) return new float[0];
        double sumSq = 0.0;
        for (float x : v) sumSq += (double) x * (double) x;
        double norm = Math.sqrt(sumSq);
        if (norm <= 1e-12) return v;
        float[] out = new float[v.length];
        for (int i = 0; i < v.length; i++) {
            out[i] = (float) (v[i] / norm);
        }
        return out;
    }

    public static double dotProduct(float[] a, float[] b) {
        if (a == null || b == null) return 0.0;
        int n = Math.min(a.length, b.length);
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += (double) a[i] * (double) b[i];
        return sum;
    }

    private static byte[] decodeFileToJpegBytes(File imgFile, int maxDim, int quality) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(imgFile.getAbsolutePath(), bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null;
        int sample = 1;
        int maxSide = Math.max(bounds.outWidth, bounds.outHeight);
        while (maxSide / (sample * 2) >= maxDim) sample *= 2;
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sample;
        Bitmap bmp = BitmapFactory.decodeFile(imgFile.getAbsolutePath(), opts);
        if (bmp == null) return null;
        try {
            return bitmapToJpegBytes(bmp, maxDim, quality);
        } finally {
            if (!bmp.isRecycled()) bmp.recycle();
        }
    }

    private static byte[] downscaleToJpegBytes(byte[] rawBytes, int maxDim, int quality) {
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.length, bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return rawBytes;
        int sample = 1;
        int maxSide = Math.max(bounds.outWidth, bounds.outHeight);
        while (maxSide / (sample * 2) >= maxDim) sample *= 2;
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = sample;
        Bitmap bmp = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.length, opts);
        if (bmp == null) return rawBytes;
        try {
            return bitmapToJpegBytes(bmp, maxDim, quality);
        } finally {
            if (!bmp.isRecycled()) bmp.recycle();
        }
    }

    private static byte[] bitmapToJpegBytes(Bitmap src, int maxDim, int quality) {
        int w = src.getWidth();
        int h = src.getHeight();
        Bitmap target = src;
        boolean created = false;
        if (w > maxDim || h > maxDim) {
            float scale = Math.min((float) maxDim / (float) w, (float) maxDim / (float) h);
            int nw = Math.max(1, Math.round(w * scale));
            int nh = Math.max(1, Math.round(h * scale));
            target = Bitmap.createScaledBitmap(src, nw, nh, true);
            created = (target != src);
        }
        try {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            target.compress(Bitmap.CompressFormat.JPEG, quality, baos);
            return baos.toByteArray();
        } finally {
            if (created && target != null && !target.isRecycled()) {
                target.recycle();
            }
        }
    }

    private static float[] readCachedVector(File file) {
        if (file == null || !file.isFile() || file.length() < 8L) return null;
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            if (dis.readInt() != VECTOR_CACHE_MAGIC) return null;
            int len = dis.readInt();
            if (len <= 0 || len > 8192) return null;
            float[] v = new float[len];
            for (int i = 0; i < len; i++) v[i] = dis.readFloat();
            return v;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static void writeCachedVector(File file, float[] vec) {
        if (file == null || vec == null || vec.length == 0) return;
        File tmp = new File(file.getParentFile(), file.getName() + ".tmp");
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
            dos.writeInt(VECTOR_CACHE_MAGIC);
            dos.writeInt(vec.length);
            for (float x : vec) dos.writeFloat(x);
            dos.flush();
        } catch (Throwable ignored) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return;
        }
        if (!tmp.renameTo(file)) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private static List<CachedFrameVector> readCachedSceneVectors(File file, int expectedDim) {
        if (file == null || !file.isFile() || file.length() < 12L) return null;
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            if (dis.readInt() != SCENE_CACHE_MAGIC) return null;
            int count = dis.readInt();
            int dim = dis.readInt();
            if (count <= 0 || count > 128 || dim != expectedDim) return null;
            List<CachedFrameVector> list = new ArrayList<>(count);
            for (int i = 0; i < count; i++) {
                long ts = dis.readLong();
                float[] v = new float[dim];
                for (int j = 0; j < dim; j++) v[j] = dis.readFloat();
                list.add(new CachedFrameVector(ts, v));
            }
            return list;
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static void writeCachedSceneVectors(File file, List<CachedFrameVector> frames) {
        if (file == null || frames == null || frames.isEmpty()) return;
        int dim = frames.get(0).vector.length;
        File tmp = new File(file.getParentFile(), file.getName() + ".tmp");
        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
            dos.writeInt(SCENE_CACHE_MAGIC);
            dos.writeInt(frames.size());
            dos.writeInt(dim);
            for (CachedFrameVector f : frames) {
                dos.writeLong(f.timestampMs);
                for (float x : f.vector) dos.writeFloat(x);
            }
            dos.flush();
        } catch (Throwable ignored) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return;
        }
        if (!tmp.renameTo(file)) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private static String sha256Hex(String input) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] dig = md.digest((input != null ? input : "").getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(dig.length * 2);
            for (byte b : dig) sb.append(String.format(Locale.US, "%02x", b & 0xFF));
            return sb.toString();
        } catch (Throwable ignored) {
            return Integer.toHexString(input != null ? input.hashCode() : 0);
        }
    }

    public static JSONObject buildStatusJson(KoraEmbeddingGemmaEngine instance, File[] modelRoots) {
        JSONObject obj = new JSONObject();
        try {
            List<ModelCandidate> models = discoverEmbeddingModels(modelRoots);
            JSONArray arr = new JSONArray();
            for (ModelCandidate m : models) {
                JSONObject e = new JSONObject();
                e.put("name", m.name);
                e.put("path", m.path);
                e.put("sizeBytes", m.sizeBytes);
                arr.put(e);
            }
            obj.put("available", !models.isEmpty());
            obj.put("loaded", instance != null && instance.isLoaded());
            obj.put("loadedModel", instance != null ? instance.getLoadedModelName() : "");
            obj.put("loadedPath", instance != null ? instance.getLoadedModelPath() : "");
            obj.put("backend", instance != null ? instance.getActiveBackend() : "");
            obj.put("precision", instance != null ? instance.getActivePrecision() : PRECISION_FLOAT32);
            obj.put("allowedPrecisions", new JSONArray().put(PRECISION_BFLOAT16).put(PRECISION_FLOAT32));
            obj.put("float16Forbidden", true);
            obj.put("models", arr);
        } catch (Throwable ignored) {}
        return obj;
    }
}
