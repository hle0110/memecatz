# Launch checklist

What is left before sharing the site widely. Everything in the first table needs the owner's accounts.

## Owner steps

| Step | Where | Why |
|---|---|---|
| Apply for the Giphy production key, then replace the `GIPHY_API_KEY` secret | developers.giphy.com, then Cloudflare | The beta key allows 100 calls an hour for all visitors together; after that the site falls back to backup photos |
| Buy and connect a domain (optional) | Cloudflare, Workers Custom Domains | A shorter address to share. The domain's DNS must be on Cloudflare |
| Set the build variable `SKIP_DEPENDENCY_INSTALL` = `1` | Cloudflare, the Worker's Settings, Builds | Stops every build installing the desktop app's Python packages |
| Protect `main`: require a pull request and the four CI checks, with 0 required reviews, and block force pushes | GitHub, Settings, Rules, Rulesets | Nothing reaches the live site without passing tests |
| Turn on Dependabot alerts and automatic deletion of merged branches | GitHub, Settings | Security updates only arrive with alerts on |

## Test on real devices

| Device | Check |
|---|---|
| iPhone, Safari | Camera starts, both pictures and the Start button fit one screen, Daily challenge works, share image saves |
| Android, Chrome | The same |
| Windows and Mac, a real webcam | Faces and gestures are easy to reach; the "stop" open palm shows the dog clip when Dogs is selected |
| A link opened inside a social app | The page either works or says to open it in a normal browser |
| A slow connection | The loading message shows and reactions appear |

## Check the shared link

Paste the site address into a chat or a link preview tool and confirm the dog picture, title and description show. The picture is `web/social.jpg`, made by `dev/make_social_image.py`.

## After connecting a domain

Change the address in `web/index.html` (`og:url`, `og:image`, the canonical link), `web/sitemap.xml`, `web/robots.txt`, `tests/web_page.test.mjs`, `README.md` and `docs/TESTING.md`, then run the tests.
