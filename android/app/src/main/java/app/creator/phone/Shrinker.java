package app.creator.phone;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.provider.OpenableColumns;

import androidx.media3.common.MediaItem;
import androidx.media3.common.MimeTypes;
import androidx.media3.effect.Presentation;
import androidx.media3.transformer.Composition;
import androidx.media3.transformer.DefaultEncoderFactory;
import androidx.media3.transformer.EditedMediaItem;
import androidx.media3.transformer.EditedMediaItemSequence;
import androidx.media3.transformer.Effects;
import androidx.media3.transformer.ExportException;
import androidx.media3.transformer.ExportResult;
import androidx.media3.transformer.ProgressHolder;
import androidx.media3.transformer.Transformer;
import androidx.media3.transformer.VideoEncoderSettings;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Makes picked videos smaller before they're uploaded: anything sharper than 1080p (4K, 1440p) is re-encoded to
 * 1080p on the phone's hardware video encoder. The computer cuts everything to 1080p anyway, so nothing visible is
 * lost, and a 4K clip shrinks to roughly a quarter of its size. Photos and videos that are already 1080p or smaller
 * are passed on untouched. If a video can't be shrunk (unusual format, encoder trouble), the original is used.
 */
class Shrinker {
    interface Listener {
        void onProgress(int index, int count, int pct);
        void onDone(Uri[] result, int shrunk, int failed);
    }

    static final int SHORT_SIDE = 1080;

    private final Context ctx;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final Uri[] input;
    private final Uri[] output;
    private final Listener listener;
    private final File dir;
    private final List<Integer> todo = new ArrayList<>();
    private Transformer current;
    private int pos = -1, shrunk, failed;
    private boolean stopped;
    private final long batch = System.currentTimeMillis();

    Shrinker(Context ctx, Uri[] picked, Listener listener) {
        this.ctx = ctx.getApplicationContext();
        this.input = picked;
        this.output = picked.clone();
        this.listener = listener;
        this.dir = new File(ctx.getCacheDir(), "shrunk");
    }

    /** Deletes shrunk copies from earlier uploads (older than a day, so an upload still running keeps its files). */
    static void cleanUp(Context ctx) {
        File[] old = new File(ctx.getCacheDir(), "shrunk").listFiles();
        if (old == null) return;
        long cutoff = System.currentTimeMillis() - 24 * 3600 * 1000L;
        for (File f : old) {
            if (f.lastModified() >= cutoff) continue;
            File[] inside = f.listFiles();
            if (inside != null) for (File g : inside) g.delete();
            f.delete();
        }
    }

    /** Which picked files need shrinking. Reads each video's header, so call it off the UI thread. */
    int plan() {
        for (int i = 0; i < input.length; i++) {
            if (needsShrinking(input[i])) todo.add(i);
        }
        return todo.size();
    }

    boolean needsShrinking(Uri uri) {
        String type = ctx.getContentResolver().getType(uri);
        if (type != null && !type.startsWith("video/")) return false;
        int[] size = displaySize(uri);
        return size != null && Math.min(size[0], size[1]) > SHORT_SIDE;
    }

    /** Width and height as the video is shown (after its rotation flag), or null if it isn't a readable video. */
    private int[] displaySize(Uri uri) {
        MediaMetadataRetriever r = new MediaMetadataRetriever();
        try {
            r.setDataSource(ctx, uri);
            if (r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_HAS_VIDEO) == null) return null;
            int w = Integer.parseInt(r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH));
            int h = Integer.parseInt(r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT));
            String rot = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION);
            if (rot != null && (rot.equals("90") || rot.equals("270"))) return new int[]{h, w};
            return new int[]{w, h};
        } catch (Exception e) {
            return null;
        } finally {
            try { r.release(); } catch (Exception ignored) { }
        }
    }

    private float frameRate(Uri uri) {
        MediaExtractor ex = new MediaExtractor();
        try {
            ex.setDataSource(ctx, uri, null);
            for (int i = 0; i < ex.getTrackCount(); i++) {
                MediaFormat f = ex.getTrackFormat(i);
                String mime = f.getString(MediaFormat.KEY_MIME);
                if (mime != null && mime.startsWith("video/") && f.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                    try { return f.getInteger(MediaFormat.KEY_FRAME_RATE); }
                    catch (ClassCastException e) { return f.getFloat(MediaFormat.KEY_FRAME_RATE); }
                }
            }
        } catch (Exception ignored) {
        } finally {
            ex.release();
        }
        return 30;
    }

    /** Starts shrinking (after plan()). Must be called on the UI thread; the listener is called there too. */
    void start() {
        dir.mkdirs();
        next();
    }

    /** Stops and hands back the originals for whatever wasn't finished. */
    void stop() {
        if (stopped) return;
        stopped = true;
        if (current != null) {
            try { current.cancel(); } catch (Exception ignored) { }
            current = null;
        }
    }

    private void next() {
        if (stopped) return;
        pos++;
        if (pos >= todo.size()) {
            listener.onDone(output, shrunk, failed);
            return;
        }
        int i = todo.get(pos);
        Uri src = input[i];
        // Probing is quick, but it still reads the file: do it off the UI thread, then start the encoder here.
        new Thread(() -> {
            int[] size = displaySize(src);
            float fps = frameRate(src);
            String name = baseName(src);
            ui.post(() -> {
                if (stopped) return;
                if (size == null) { failed++; next(); return; }
                encode(i, src, size, fps, name);
            });
        }).start();
    }

    private void encode(int i, Uri src, int[] size, float fps, String name) {
        // Scale so the shorter side is 1080, keeping the shape; encoders want even sizes.
        float k = (float) SHORT_SIDE / Math.min(size[0], size[1]);
        int w = Math.round(size[0] * k / 2) * 2, h = Math.round(size[1] * k / 2) * 2;
        // Generous bitrates: this is the source the computer cuts from, not the final post.
        int bitrate = fps > 40 ? 16_000_000 : 10_000_000;
        // Its own folder per video, so two picked files with the same name can't overwrite each other.
        File folder = new File(dir, batch + "-" + i);
        folder.mkdirs();
        File out = new File(folder, name + ".mp4");
        if (out.exists()) out.delete();

        EditedMediaItem item = new EditedMediaItem.Builder(MediaItem.fromUri(src))
                .setEffects(new Effects(Collections.emptyList(),
                        Collections.singletonList(Presentation.createForWidthAndHeight(w, h, Presentation.LAYOUT_SCALE_TO_FIT))))
                .build();
        Composition.Builder cb = new Composition.Builder(new EditedMediaItemSequence(item));
        // HDR phone videos: turn them into normal (SDR) colours, which is what the computer edits and posts.
        if (Build.VERSION.SDK_INT >= 29) cb.setHdrMode(Composition.HDR_MODE_TONE_MAP_HDR_TO_SDR_USING_OPEN_GL);
        Composition composition = cb.build();

        Transformer t = new Transformer.Builder(ctx)
                .setVideoMimeType(MimeTypes.VIDEO_H264)
                .setEncoderFactory(new DefaultEncoderFactory.Builder(ctx)
                        .setRequestedVideoEncoderSettings(new VideoEncoderSettings.Builder().setBitrate(bitrate).build())
                        .setEnableFallback(true)
                        .build())
                .addListener(new Transformer.Listener() {
                    @Override
                    public void onCompleted(Composition c, ExportResult r) {
                        if (stopped) return;
                        current = null;
                        if (out.length() > 0) { output[i] = Uri.fromFile(out); shrunk++; }
                        else failed++;
                        next();
                    }

                    @Override
                    public void onError(Composition c, ExportResult r, ExportException e) {
                        if (stopped) return;
                        current = null;
                        out.delete();
                        failed++;        // keep the original for this one
                        next();
                    }
                })
                .build();
        current = t;
        listener.onProgress(pos, todo.size(), 0);
        t.start(composition, out.getAbsolutePath());
        poll(t);
    }

    private void poll(Transformer t) {
        ui.postDelayed(() -> {
            if (stopped || current != t) return;
            ProgressHolder p = new ProgressHolder();
            if (t.getProgress(p) == Transformer.PROGRESS_STATE_AVAILABLE) listener.onProgress(pos, todo.size(), p.progress);
            poll(t);
        }, 500);
    }

    /** The picked file's name without its extension, made safe for a file name. */
    private String baseName(Uri uri) {
        String name = null;
        ContentResolver cr = ctx.getContentResolver();
        try (Cursor c = cr.query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) name = c.getString(0);
        } catch (Exception ignored) { }
        if (name == null) name = uri.getLastPathSegment();
        if (name == null) name = "video";
        int dot = name.lastIndexOf('.');
        if (dot > 0) name = name.substring(0, dot);
        name = name.replaceAll("[^A-Za-z0-9._ -]", "_").trim();
        return name.isEmpty() ? "video" : name;
    }
}
