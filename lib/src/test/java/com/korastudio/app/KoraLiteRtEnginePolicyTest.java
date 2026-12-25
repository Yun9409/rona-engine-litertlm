package com.korastudio.app;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.Test;

public class KoraLiteRtEnginePolicyTest {

    @Test
    public void fourKMultiTurnReuseAllowedWithAltUserFpWhileWithinHeadroom() {
        List<String> cached = Arrays.asList("u:raw-turn1-with-turn-context", "m:reply1");
        List<String> incoming = Arrays.asList("u:clean-turn1", "m:reply1");
        assertTrue(
            KoraLiteRtEngine.matchesLiteRtCachedTranscript(
                incoming,
                cached,
                null,
                "u:clean-turn1"
            )
        );
        assertEquals(2350, KoraLiteRtEngine.computeLiteRtReuseMaxAllowedTokens(4096));
        assertTrue(KoraLiteRtEngine.hasLiteRtReuseTokenHeadroom(4096, 1800, 400));
        assertFalse(KoraLiteRtEngine.hasLiteRtReuseTokenHeadroom(4096, 2000, 350));
        assertFalse(KoraLiteRtEngine.hasLiteRtReuseTokenHeadroom(4096, 2350, 1));
    }

    @Test
    public void largerContextHeadroomPreservesSafetyMargin() {
        assertEquals(6144, KoraLiteRtEngine.computeLiteRtReuseMaxAllowedTokens(8192));
        assertTrue(KoraLiteRtEngine.hasLiteRtReuseTokenHeadroom(8192, 5000, 1000));
        assertFalse(KoraLiteRtEngine.hasLiteRtReuseTokenHeadroom(8192, 5500, 700));
    }

    @Test
    public void tightRamTriggersPreSweepEvenBelowTwoGbModel() {
        long mb = 1024L * 1024L;
        // 1.7GB model with 3.5GB available -> 1.8GB remaining (< 2200MB) => sweep
        assertTrue(KoraLiteRtEngine.shouldSweepRamBeforeLiteRtLoad(1700L * mb, 3500L * mb));
        // 1.7GB model with 5.0GB available -> 3.3GB remaining (>= 2200MB) => no sweep
        assertFalse(KoraLiteRtEngine.shouldSweepRamBeforeLiteRtLoad(1700L * mb, 5000L * mb));
        // >2GB model always sweeps regardless of available RAM
        assertTrue(KoraLiteRtEngine.shouldSweepRamBeforeLiteRtLoad(2200L * mb, 10000L * mb));
    }

    @Test
    public void closeBackendQuietlyHandlesAutoCloseableReflectiveAndErrors() {
        AtomicInteger closeCount = new AtomicInteger();
        AutoCloseable autoBackend = closeCount::incrementAndGet;
        KoraLiteRtEngine.closeBackendQuietly(autoBackend);
        assertEquals(1, closeCount.get());

        Object reflectiveBackend = new Object() {
            @SuppressWarnings("unused")
            public void close() {
                closeCount.incrementAndGet();
            }
        };
        KoraLiteRtEngine.closeBackendQuietly(reflectiveBackend);
        assertEquals(2, closeCount.get());

        AutoCloseable throwingBackend = () -> {
            throw new IllegalStateException("already closed");
        };
        KoraLiteRtEngine.closeBackendQuietly(throwingBackend);
        KoraLiteRtEngine.closeBackendQuietly(null);
    }
}
