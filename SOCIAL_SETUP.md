# Connecting your social accounts

Every platform only lets an app post after you register it with them. You do this once per platform, for your own
accounts. It takes about 10 minutes each. You end up with two keys per platform. Paste them into the app under
**Settings → Social accounts: developer keys**, then press **Connect** under **Connect accounts**.

Never paste these keys into a chat or share them. They are saved only on this computer, in `social.json`, which
is not uploaded to GitHub.

Connecting has to happen in the browser on the computer that runs the app (http://localhost:8765). After that,
posting also works from your phone.

What each platform allows for an app that only you use:

| Platform | What works now | What's limited until the platform reviews your app |
|---|---|---|
| YouTube | Shorts and long-form upload straight to your channel | Uploads stay **private** until Google's audit passes (step 6 below) |
| Facebook Page | Shorts as Reels, long-form as Page videos, public | Nothing, as long as the app is switched to Live (step 5) |
| Instagram | Shorts as Reels, public | Nothing, as long as the app is switched to Live |
| TikTok | Shorts land in your TikTok inbox; you tap the notification in TikTok to post, and choose who sees it there | Direct posting without that tap needs TikTok's audit, and until then only works on private accounts, so the app uses the inbox route |

## YouTube

1. Go to https://console.cloud.google.com, sign in with the Google account that owns your channel, and create a
   project called **Creator App**.
2. **APIs & Services → Library**, search **YouTube Data API v3**, press **Enable**.
3. **Google Auth Platform** (or **OAuth consent screen**) → **Get started**. App name: Creator App. Your email as
   support and contact email. Audience: **External**.
4. **Audience** → press **Publish app** so the status says **In production**. (In "Testing", Google signs you out
   every 7 days.)
5. **Clients → Create client**. Application type: **Desktop app**, name: Creator App → **Create**. Copy the
   **Client ID** and **Client secret** into the app's Settings, then press **Connect YouTube**. Google will warn
   "Google hasn't verified this app": that's your own app, so press **Advanced → Go to Creator App**.
6. To make uploads public: fill in the YouTube API audit form at
   https://support.google.com/youtube/contact/yt_api_form (say it's a personal tool that uploads to your own channel).
   Until it's approved, videos the app uploads are locked to private, and Google says they stay private even after
   approval. So until then, keep using **Download** for YouTube videos you want public.

## Facebook Page and Instagram (one Meta app for both)

Your Instagram must be a Creator or Business account **linked to your Facebook Page** (Instagram app → Settings →
Accounts Center, or Facebook Page settings → Linked accounts).

1. Go to https://developers.facebook.com → **My Apps → Create app**. Name: Creator App.
2. Use cases: pick **Manage everything on your Page** and **Manage messaging & content on Instagram** (when asked,
   choose **API setup with Facebook login**). Business portfolio: pick yours, or skip if offered.
3. For each use case press **Customize** and make sure these permissions are added: `pages_show_list`,
   `pages_read_engagement`, `pages_manage_posts`, `business_management`, `instagram_basic`,
   `instagram_content_publish`.
4. **Facebook Login** (or Facebook Login for Business) **→ Settings → Valid OAuth Redirect URIs**: add
   `http://localhost:8765/oauth/facebook/callback` and `http://localhost:8765/oauth/instagram/callback`, then save.
5. **App settings → Basic**: add a Privacy Policy URL (https://tomsch182.github.io/creator-app/ is fine for
   personal use) and a category, save, then switch **App mode** from Development to **Live**. While the app is in
   Development, its posts are only visible to you. You don't need App Review, because you're the app's admin.
6. Copy the **App ID** and **App secret** into the app's Settings. Press **Connect Facebook Page** and
   **Connect Instagram**. In the Facebook window, tick your Page and your Instagram account.

## TikTok

1. Go to https://developers.tiktok.com, sign in, **Manage apps → Connect an app**. Name: Creator App. Platform:
   **Desktop**. Terms and Privacy URL: https://tomsch182.github.io/creator-app/ is fine.
2. **Add products**: **Login Kit** and **Content Posting API**. Under Login Kit, add the redirect URI
   `http://localhost:8765/oauth/tiktok/callback`. Scopes needed: `user.info.basic` and `video.upload`.
3. Use **Sandbox** (switch at the top of the app page): create a sandbox, add your TikTok account under **Target
   users**, and copy the sandbox **Client key** and **Client secret** into the app's Settings. Then press
   **Connect TikTok**. (The live keys only work after TikTok reviews the app, which needs a demo video. Sandbox
   is enough for your own account.)
4. When you approve a short, it shows up as a notification in the TikTok app. Tap it, check it, choose who can
   see it, and post.

## If something goes wrong

The review queue shows the platform's own error message under the draft. Press **Post to …** to try again. Errors
that mention permissions or scopes usually mean a permission from the list above is missing or wasn't ticked in
the sign-in window: add it, then **Disconnect** and **Connect** again.
