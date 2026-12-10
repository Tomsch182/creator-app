package app.creator.phone;

import android.app.Activity;
import android.app.AlertDialog;
import android.app.DownloadManager;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.webkit.CookieManager;
import android.webkit.URLUtil;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import org.json.JSONObject;

/**
 * Creator App for Android: a window onto the Creator App running on your computer.
 * It finds the computer on your home Wi-Fi by itself (port 8765), remembers it, and shows the same screens
 * as the computer's browser. The computer does all the cutting; the phone uploads and reviews.
 * Away from home Wi-Fi it uses the computer's internet address (a Cloudflare tunnel, if set up on the computer),
 * and it switches between the two by itself when the phone joins or leaves the Wi-Fi.
 */
public class MainActivity extends Activity {
    static final int PORT = 8765;
    static final int PICK_VIDEO = 1;

    private WebView web;
    private LinearLayout status;
    private TextView statusTitle, statusText;
    private ProgressBar spinner;
    private LinearLayout buttons;
    private ValueCallback<Uri[]> pendingChooser;
    private FrameLayout root;
    private View fullView;                                   // the video while it plays fullscreen
    private WebChromeClient.CustomViewCallback fullDone;
    private SharedPreferences prefs;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private volatile boolean searching;
    private final AtomicBoolean choosing = new AtomicBoolean();
    private String current;                                  // the address the app is showing now
    private long learnedAt;
    private ConnectivityManager.NetworkCallback netWatch;
    private LinearLayout shrinkView;                         // "Making your videos smaller…" while it runs
    private TextView shrinkText;
    private ProgressBar shrinkBar;
    private Shrinker shrinker;
    private Runnable shrinkFull, shrinkCancel;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        // Uploads stop if the phone locks, so keep the screen on while the app is open.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(Color.parseColor("#050505"));
        getWindow().setNavigationBarColor(Color.parseColor("#050505"));
        prefs = getSharedPreferences("creator", MODE_PRIVATE);

        root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#050505"));
        web = new WebView(this);
        setUpWeb();
        root.addView(web, new FrameLayout.LayoutParams(-1, -1));
        root.addView(buildStatus(), new FrameLayout.LayoutParams(-1, -1));
        root.addView(buildShrinkView(), new FrameLayout.LayoutParams(-1, -1));
        new Thread(() -> Shrinker.cleanUp(this)).start();
        setContentView(root);

        if (saved != null && web.restoreState(saved) != null) {
            status.setVisibility(View.GONE);
            current = web.getUrl() == null ? null : baseOf(web.getUrl());
        } else {
            connect();
        }
        watchNetwork();
    }

    // ---------- finding the computer ----------

    private void connect() {
        if (!choosing.compareAndSet(false, true)) return;
        showStatus("Looking for your computer…",
                "Make sure Creator App is running on your computer (the black window is open).",
                true);
        new Thread(() -> {
            String result;
            try {
                result = choose();
            } finally {
                choosing.set(false);
            }
            ui.post(() -> {
                if (result != null) open(result);
                else notFound();
            });
        }).start();
    }

    /**
     * Where to reach the computer right now: directly over home Wi-Fi if it answers there, otherwise its internet
     * address (the tunnel). Null if neither answers. Slow (up to ~10 s): never on the UI thread.
     */
    private String choose() {
        String last = prefs.getString("server", null);
        String remote = prefs.getString("remote", null);
        String token = prefs.getString("token", null);
        // Ask the internet address at the same time, so being away from home doesn't take longer than the Wi-Fi search.
        AtomicReference<Boolean> remoteOk = new AtomicReference<>();
        Thread probe = null;
        if (remote != null && token != null) {
            probe = new Thread(() -> remoteOk.set(remoteWorks(remote, token)));
            probe.start();
        }
        if (last != null && isCreatorApp(last, 2000)) return last;
        String found = scan();
        if (found != null) return found;
        if (probe != null) {
            try { probe.join(10000); } catch (InterruptedException ignored) { }
            if (Boolean.TRUE.equals(remoteOk.get())) return remote;
        }
        return null;
    }

    /** True if the computer answers at its internet address and still accepts this phone's key. */
    static boolean remoteWorks(String remote, String token) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(remote + "api/remote").openConnection();
            c.setConnectTimeout(8000);
            c.setReadTimeout(8000);
            c.setRequestProperty("Cookie", "ca_token=" + token);
            return c.getResponseCode() == 200;
        } catch (Exception e) {
            return false;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    /** On home Wi-Fi: ask the computer for its internet address and this phone's key, for when we're away. */
    private void learnRemote(String base) {
        if (!base.startsWith("http://") || System.currentTimeMillis() - learnedAt < 60000) return;
        learnedAt = System.currentTimeMillis();
        String cookie = CookieManager.getInstance().getCookie(base);
        new Thread(() -> {
            HttpURLConnection c = null;
            try {
                c = (HttpURLConnection) new URL(base + "api/remote").openConnection();
                c.setConnectTimeout(4000);
                c.setReadTimeout(4000);
                if (cookie != null) c.setRequestProperty("Cookie", cookie);
                if (c.getResponseCode() != 200) { learnedAt = 0; return; }   // not paired yet (or an older app)
                java.io.ByteArrayOutputStream buf = new java.io.ByteArrayOutputStream();
                InputStream in = c.getInputStream();
                byte[] b = new byte[4096];
                for (int n; (n = in.read(b)) > 0; ) buf.write(b, 0, n);
                JSONObject j = new JSONObject(buf.toString("UTF-8"));
                String url = j.optString("url", ""), token = j.optString("token", "");
                if (url.startsWith("https://") && !token.isEmpty()) {
                    if (!url.endsWith("/")) url += "/";
                    prefs.edit().putString("remote", url).putString("token", token).apply();
                    String u = url;
                    ui.post(() -> setRemoteCookie(u, token));
                } else {
                    prefs.edit().remove("remote").remove("token").apply();
                }
            } catch (Exception ignored) {
                learnedAt = 0;
            } finally {
                if (c != null) c.disconnect();
            }
        }).start();
    }

    private static void setRemoteCookie(String remote, String token) {
        CookieManager cm = CookieManager.getInstance();
        cm.setCookie(remote, "ca_token=" + token + "; Max-Age=315360000; Path=/; Secure; HttpOnly");
        cm.flush();
    }

    static String baseOf(String url) {
        try {
            URL u = new URL(url);
            return u.getProtocol() + "://" + u.getAuthority() + "/";
        } catch (Exception e) {
            return null;
        }
    }

    // ---------- switching between home Wi-Fi and the internet by itself ----------

    private final Runnable recheck = this::recheck;

    private void watchNetwork() {
        ConnectivityManager cm = (ConnectivityManager) getSystemService(Context.CONNECTIVITY_SERVICE);
        if (cm == null) return;
        netWatch = new ConnectivityManager.NetworkCallback() {
            @Override public void onAvailable(Network n) { soon(2500); }
            @Override public void onLost(Network n) { soon(2500); }
        };
        try {
            cm.registerDefaultNetworkCallback(netWatch);
        } catch (Exception e) {
            netWatch = null;
        }
    }

    private void soon(long ms) {
        ui.removeCallbacks(recheck);
        ui.postDelayed(recheck, ms);
    }

    /** The phone joined or left a network: use home Wi-Fi if the computer is there now, the internet otherwise. */
    private void recheck() {
        if (status.getVisibility() == View.VISIBLE) {      // "can't find your computer" (or still looking)
            if (buttons.getVisibility() == View.VISIBLE) connect();
            return;
        }
        if (shrinker != null) { soon(30000); return; }       // don't reload the page while videos are being shrunk
        if (!choosing.compareAndSet(false, true)) { soon(5000); return; }
        new Thread(() -> {
            String best;
            try {
                best = choose();
            } finally {
                choosing.set(false);
            }
            ui.post(() -> {
                if (best == null || best.equals(current)) return;
                if (best.startsWith("http://") && current != null && current.startsWith("https://")) {
                    // Back home. Don't cut off an upload that's still going over the internet; switch afterwards.
                    web.evaluateJavascript("(window.caBusy && window.caBusy()) ? 1 : 0", v -> {
                        if ("1".equals(v)) soon(30000);
                        else open(best);
                    });
                } else {
                    open(best);
                }
            });
        }).start();
    }

    /** Ask every address on this Wi-Fi (x.y.z.1 to .254) whether Creator App answers on port 8765. */
    private String scan() {
        if (searching) return null;
        searching = true;
        try {
            List<String> prefixes = localPrefixes();
            if (prefixes.isEmpty()) return null;
            AtomicReference<String> hit = new AtomicReference<>();
            ExecutorService pool = Executors.newFixedThreadPool(48);
            for (String prefix : prefixes) {
                for (int i = 1; i < 255; i++) {
                    String base = "http://" + prefix + i + ":" + PORT + "/";
                    pool.execute(() -> {
                        if (hit.get() == null && isCreatorApp(base, 1200)) hit.compareAndSet(null, base);
                    });
                }
            }
            pool.shutdown();
            long deadline = System.currentTimeMillis() + 20000;
            while (hit.get() == null && !pool.isTerminated() && System.currentTimeMillis() < deadline) {
                pool.awaitTermination(200, TimeUnit.MILLISECONDS);
            }
            pool.shutdownNow();
            return hit.get();
        } catch (InterruptedException e) {
            return null;
        } finally {
            searching = false;
        }
    }

    /** "192.168.1." for each Wi-Fi/Ethernet address this phone has. */
    private static List<String> localPrefixes() {
        List<String> out = new ArrayList<>();
        try {
            for (NetworkInterface ni : Collections.list(NetworkInterface.getNetworkInterfaces())) {
                if (!ni.isUp() || ni.isLoopback()) continue;
                String name = ni.getName();
                if (name.startsWith("rmnet") || name.startsWith("ccmni") || name.startsWith("dummy")) continue; // mobile data
                for (InetAddress a : Collections.list(ni.getInetAddresses())) {
                    if (a instanceof Inet4Address && a.isSiteLocalAddress()) {
                        String ip = a.getHostAddress();
                        String prefix = ip.substring(0, ip.lastIndexOf('.') + 1);
                        if (!out.contains(prefix)) out.add(prefix);
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return out;
    }

    static boolean isCreatorApp(String base, int timeoutMs) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(base + "api/hello").openConnection();
            c.setConnectTimeout(timeoutMs);
            c.setReadTimeout(timeoutMs);
            if (c.getResponseCode() != 200) return false;
            byte[] buf = new byte[200];
            InputStream in = c.getInputStream();
            int n = in.read(buf);
            return n > 0 && new String(buf, 0, n, "UTF-8").contains("creator-app");
        } catch (Exception e) {
            return false;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    private void open(String base) {
        boolean home = base.startsWith("http://");
        if (home) {
            prefs.edit().putString("server", base).apply();
        } else {
            String token = prefs.getString("token", null);
            if (token != null) setRemoteCookie(base, token);
        }
        if (current != null && !current.equals(base)) {
            Toast.makeText(this, home ? "On home Wi-Fi: connected straight to your computer"
                    : "Away from home: connected to your computer over the internet", Toast.LENGTH_SHORT).show();
        }
        current = base;
        status.setVisibility(View.GONE);
        web.loadUrl(base);
    }

    private void notFound() {
        showStatus("Can't find your computer",
                "1. On your computer, double-click start.bat and keep the black window open.\n\n"
                        + "2. Put this phone on the same Wi-Fi as the computer (not mobile data).\n\n"
                        + "3. If Windows asked whether to allow Python, it must be allowed. Close the black window, "
                        + "start it again and click Allow.\n\n"
                        + (prefs.getString("remote", null) != null
                            ? "Away from home, the computer must be on, online, and running Creator App.\n\n"
                            : "To use the app away from home, set up internet access on the computer (tunnel-setup.bat), "
                            + "then open this app once on home Wi-Fi.\n\n")
                        + "Then tap Try again.",
                false);
    }

    private void askAddress() {
        EditText input = new EditText(this);
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        input.setHint("192.168.1.23");
        String last = prefs.getString("server", "");
        input.setText(last.replace("http://", "").replace(":" + PORT + "/", ""));
        new AlertDialog.Builder(this)
                .setTitle("Computer's address")
                .setMessage("It's shown in the black Creator App window and in the app's Settings on your computer.")
                .setView(input)
                .setPositiveButton("Connect", (d, w) -> {
                    String t = input.getText().toString().trim().replace("http://", "").replaceAll("/+$", "");
                    if (t.isEmpty()) return;
                    if (!t.contains(":")) t = t + ":" + PORT;
                    String base = "http://" + t + "/";
                    showStatus("Connecting…", base, true);
                    new Thread(() -> {
                        boolean ok = isCreatorApp(base, 4000);
                        ui.post(() -> {
                            if (ok) open(base);
                            else {
                                notFound();
                                Toast.makeText(this, "Nothing answered at " + base, Toast.LENGTH_LONG).show();
                            }
                        });
                    }).start();
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    // ---------- the app's screens (from the computer) ----------

    private void setUpWeb() {
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(true);
        CookieManager.getInstance().setAcceptCookie(true);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onReceivedError(WebView v, WebResourceRequest req, WebResourceError err) {
                if (req.isForMainFrame()) connect(); // computer went away or changed address
            }

            @Override
            public void onReceivedHttpError(WebView v, WebResourceRequest req, WebResourceResponse res) {
                // Cloudflare answers 502/530 when the computer or the app is off: look again (maybe we're home now).
                if (req.isForMainFrame() && res.getStatusCode() >= 500) connect();
            }

            @Override
            public void onPageFinished(WebView v, String url) {
                String base = baseOf(url);
                if (base != null && base.equals(current)) learnRemote(base);
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            // The video player's fullscreen button: WebView hands us the video view and we cover the screen with it.
            @Override
            public void onShowCustomView(View view, CustomViewCallback cb) {
                if (fullView != null) { cb.onCustomViewHidden(); return; }
                fullView = view;
                fullDone = cb;
                view.setBackgroundColor(Color.BLACK);
                root.addView(view, new FrameLayout.LayoutParams(-1, -1));
                web.setVisibility(View.GONE);
                setRequestedOrientation(android.content.pm.ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR);
                getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                        | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
            }

            @Override
            public void onHideCustomView() { leaveFullscreen(); }

            @Override
            public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams params) {
                if (pendingChooser != null) pendingChooser.onReceiveValue(null);
                pendingChooser = cb;
                Intent pick = new Intent(Intent.ACTION_GET_CONTENT);
                pick.addCategory(Intent.CATEGORY_OPENABLE);
                // Offer what the page asks for: videos and photos for uploads, audio for the music track.
                java.util.LinkedHashSet<String> mimes = new java.util.LinkedHashSet<>();
                for (String a : params.getAcceptTypes()) {
                    for (String t : a.split(",")) {
                        t = t.trim().toLowerCase(java.util.Locale.ROOT);
                        if (t.contains("/")) mimes.add(t);
                    }
                }
                if (mimes.isEmpty()) mimes.add("video/*");
                if (mimes.size() == 1) {
                    pick.setType(mimes.iterator().next());
                } else {
                    pick.setType("*/*");
                    pick.putExtra(Intent.EXTRA_MIME_TYPES, mimes.toArray(new String[0]));
                }
                boolean photos = mimes.stream().anyMatch(m -> m.startsWith("image/"));
                boolean many = params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE;
                if (many) pick.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                try {
                    startActivityForResult(Intent.createChooser(pick,
                            photos ? "Choose videos and photos" : many ? "Choose videos" : "Choose a file"), PICK_VIDEO);
                } catch (Exception e) {
                    pendingChooser = null;
                    return false;
                }
                return true;
            }
        });
        // "Download" on a draft saves the video into the phone's Downloads, ready to post by hand.
        web.setDownloadListener((url, userAgent, disposition, mime, length) -> {
            try {
                String name = URLUtil.guessFileName(url, disposition, mime);
                DownloadManager.Request r = new DownloadManager.Request(Uri.parse(url));
                String cookie = CookieManager.getInstance().getCookie(url);
                if (cookie != null) r.addRequestHeader("Cookie", cookie);
                r.setTitle(name);
                r.setMimeType(mime);
                r.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                r.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, name);
                ((DownloadManager) getSystemService(Context.DOWNLOAD_SERVICE)).enqueue(r);
                Toast.makeText(this, "Saving " + name + " to Downloads", Toast.LENGTH_SHORT).show();
            } catch (Exception e) {
                Toast.makeText(this, "Couldn't save the video: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        });
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (request == PICK_VIDEO && pendingChooser != null) {
            Uri[] picked = null;
            if (result == RESULT_OK && data != null && data.getClipData() != null) {
                // Several videos picked: parseResult only reads the first one.
                android.content.ClipData clips = data.getClipData();
                picked = new Uri[clips.getItemCount()];
                for (int i = 0; i < picked.length; i++) picked[i] = clips.getItemAt(i).getUri();
            } else {
                picked = WebChromeClient.FileChooserParams.parseResult(result, data);
            }
            ValueCallback<Uri[]> cb = pendingChooser;
            pendingChooser = null;
            handOver(picked, cb);
            return;
        }
        super.onActivityResult(request, result, data);
    }

    private void leaveFullscreen() {
        if (fullView == null) return;
        root.removeView(fullView);
        fullView = null;
        web.setVisibility(View.VISIBLE);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_VISIBLE);
        setRequestedOrientation(android.content.pm.ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED);
        WebChromeClient.CustomViewCallback cb = fullDone;
        fullDone = null;
        if (cb != null) cb.onCustomViewHidden();
    }

    @Override
    public void onBackPressed() {
        if (shrinker != null) { if (shrinkCancel != null) shrinkCancel.run(); return; }
        if (fullView != null) { leaveFullscreen(); return; }
        if (status.getVisibility() != View.VISIBLE && web.canGoBack()) web.goBack();
        else super.onBackPressed();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (current != null) soon(800);   // may have moved between Wi-Fi and mobile data while away
    }

    @Override
    protected void onDestroy() {
        if (netWatch != null) {
            try {
                ((ConnectivityManager) getSystemService(Context.CONNECTIVITY_SERVICE)).unregisterNetworkCallback(netWatch);
            } catch (Exception ignored) { }
        }
        ui.removeCallbacks(recheck);
        super.onDestroy();
    }

    @Override
    protected void onPause() {
        super.onPause();
        CookieManager.getInstance().flush(); // keep the pairing
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (status.getVisibility() != View.VISIBLE) web.saveState(out);
    }

    // ---------- making big videos smaller before they're uploaded ----------

    /**
     * Gives the picked files to the page, which uploads them. Videos sharper than 1080p are first shrunk to 1080p on
     * the phone (see Shrinker) when the Settings say so: by default only away from home, where the upload goes over
     * mobile data or someone else's Wi-Fi and the internet; at home the Wi-Fi is fast and the original goes as it is.
     */
    private void handOver(Uri[] picked, ValueCallback<Uri[]> cb) {
        if (picked == null || picked.length == 0) { cb.onReceiveValue(picked); return; }
        web.evaluateJavascript("(window.caShrink && window.caShrink()) || 'away'", v -> {
            String mode = v == null ? "away" : v.replace("\"", "");
            boolean away = current != null && current.startsWith("https://");
            if (mode.equals("never") || (!mode.equals("always") && !away)) { cb.onReceiveValue(picked); return; }
            AtomicBoolean answered = new AtomicBoolean();
            java.util.function.Consumer<Uri[]> give = uris -> {
                if (!answered.compareAndSet(false, true)) return;
                if (shrinker != null) shrinker.stop();
                shrinker = null;
                shrinkView.setVisibility(View.GONE);
                cb.onReceiveValue(uris);
            };
            Shrinker sh = new Shrinker(this, picked, new Shrinker.Listener() {
                @Override public void onProgress(int index, int count, int pct) {
                    shrinkBar.setIndeterminate(false);
                    shrinkBar.setProgress(pct);
                    shrinkText.setText((count > 1 ? "Video " + (index + 1) + " of " + count + " · " : "") + pct + "%\n\n"
                            + "Videos sharper than 1080p (like 4K) are made smaller first, so they upload several times "
                            + "faster. Your shorts and long-form videos are 1080p either way, so they look the same.");
                }
                @Override public void onDone(Uri[] result, int shrunk, int failed) {
                    if (failed > 0) Toast.makeText(MainActivity.this, failed == 1
                            ? "One video couldn't be made smaller. It uploads at full size."
                            : failed + " videos couldn't be made smaller. They upload at full size.", Toast.LENGTH_LONG).show();
                    give.accept(result);
                }
            });
            shrinker = sh;
            shrinkFull = () -> give.accept(picked);
            shrinkCancel = () -> give.accept(null);
            shrinkBar.setIndeterminate(true);
            shrinkText.setText("Checking your videos…");
            shrinkView.setVisibility(View.VISIBLE);
            new Thread(() -> {
                int n = sh.plan();
                ui.post(() -> {
                    if (shrinker != sh) return;                    // tapped a button meanwhile
                    if (n == 0) give.accept(picked);               // nothing above 1080p: upload as it is
                    else sh.start();
                });
            }).start();
        });
    }

    private View buildShrinkView() {
        shrinkView = new LinearLayout(this);
        shrinkView.setOrientation(LinearLayout.VERTICAL);
        shrinkView.setGravity(Gravity.CENTER_HORIZONTAL);
        shrinkView.setBackgroundColor(Color.parseColor("#050505"));
        int pad = dp(28);
        shrinkView.setPadding(pad, dp(96), pad, pad);
        shrinkView.setClickable(true);
        shrinkView.setVisibility(View.GONE);

        TextView title = new TextView(this);
        title.setText("Making your videos smaller for upload");
        title.setTextSize(24);
        title.setTextColor(Color.parseColor("#F5F5F2"));
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        shrinkView.addView(title, new LinearLayout.LayoutParams(-1, -2));

        shrinkBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        shrinkBar.setMax(100);
        shrinkBar.setProgressTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#D4FF3F")));
        shrinkBar.setIndeterminateTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#D4FF3F")));
        LinearLayout.LayoutParams bp = new LinearLayout.LayoutParams(-1, dp(12));
        bp.topMargin = dp(32);
        shrinkView.addView(shrinkBar, bp);

        shrinkText = new TextView(this);
        shrinkText.setTextSize(16);
        shrinkText.setTextColor(Color.parseColor("#A3A3A3"));
        shrinkText.setLineSpacing(0, 1.25f);
        LinearLayout.LayoutParams xp = new LinearLayout.LayoutParams(-1, -2);
        xp.topMargin = dp(18);
        shrinkView.addView(shrinkText, xp);

        LinearLayout.LayoutParams gap = new LinearLayout.LayoutParams(-1, -2);
        gap.topMargin = dp(20);
        View spacer = new View(this);
        shrinkView.addView(spacer, gap);
        shrinkView.addView(button("Upload full size instead", false, v -> { if (shrinkFull != null) shrinkFull.run(); }));
        shrinkView.addView(button("Cancel", false, v -> { if (shrinkCancel != null) shrinkCancel.run(); }));
        return shrinkView;
    }

    // ---------- the "looking for your computer" screen ----------

    private View buildStatus() {
        status = new LinearLayout(this);
        status.setOrientation(LinearLayout.VERTICAL);
        status.setGravity(Gravity.CENTER_HORIZONTAL);
        status.setBackgroundColor(Color.parseColor("#050505"));
        int pad = dp(28);
        status.setPadding(pad, dp(72), pad, pad);
        status.setClickable(true);

        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.logo_mark);
        mark.setAdjustViewBounds(true);
        status.addView(mark, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(72)));

        TextView brand = new TextView(this);
        brand.setText("Creator App");
        brand.setTextSize(16);
        brand.setTextColor(Color.parseColor("#F5F5F2"));
        brand.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams bl = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        bl.topMargin = dp(14);
        status.addView(brand, bl);

        spinner = new ProgressBar(this);
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(dp(44), dp(44));
        sp.topMargin = dp(36);
        status.addView(spinner, sp);

        statusTitle = new TextView(this);
        statusTitle.setTextSize(24);
        statusTitle.setTextColor(Color.parseColor("#F5F5F2"));
        statusTitle.setTypeface(Typeface.DEFAULT_BOLD);
        statusTitle.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(-1, -2);
        tp.topMargin = dp(24);
        status.addView(statusTitle, tp);

        statusText = new TextView(this);
        statusText.setTextSize(16);
        statusText.setTextColor(Color.parseColor("#A3A3A3"));
        statusText.setLineSpacing(0, 1.25f);
        LinearLayout.LayoutParams xp = new LinearLayout.LayoutParams(-1, -2);
        xp.topMargin = dp(14);
        status.addView(statusText, xp);

        buttons = new LinearLayout(this);
        buttons.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams bp = new LinearLayout.LayoutParams(-1, -2);
        bp.topMargin = dp(28);
        status.addView(buttons, bp);
        buttons.addView(button("Try again", true, v -> connect()));
        buttons.addView(button("Type the computer's address", false, v -> askAddress()));
        return status;
    }

    private Button button(String label, boolean primary, View.OnClickListener onClick) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(16);
        b.setTextColor(primary ? Color.parseColor("#0A0A0A") : Color.parseColor("#D4FF3F"));
        if (primary) {
            b.setTypeface(Typeface.DEFAULT_BOLD);
            GradientDrawable g = new GradientDrawable();
            g.setColor(Color.parseColor("#D4FF3F"));
            g.setCornerRadius(dp(12));
            b.setBackground(g);
        } else {
            b.setBackgroundColor(Color.TRANSPARENT);
        }
        b.setOnClickListener(onClick);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(52));
        lp.topMargin = dp(10);
        b.setLayoutParams(lp);
        return b;
    }

    private void showStatus(String title, String text, boolean busy) {
        status.setVisibility(View.VISIBLE);
        statusTitle.setText(title);
        statusText.setText(text);
        spinner.setVisibility(busy ? View.VISIBLE : View.GONE);
        buttons.setVisibility(busy ? View.GONE : View.VISIBLE);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
