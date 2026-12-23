# Handover

For whoever looks after MemeCatz next, or for nobody: it is built to keep working unattended.

## What keeps working on its own

| Part | Why |
|---|---|
| The website | Plain files on Cloudflare, no server or database. Visitors always get the newest version, because browsers check for it on every visit |
| Daily challenge | Prompts are worked out from the date in the browser, with no end date |
| Face, hand and emotion tools | Fixed versions served by the site itself (`web/vendor/`), with the public copies as a backup |
| Reactions | Giphy first, then The Cat API or Dog CEO, then any clip in the pet library |
| Desktop app | A git copy updates itself at launch (only an unedited `main`; `--no-update` skips it). The face and hand models ship with the code |
| Checks | Every Monday `dev/health_check.py` checks the live site and its services; GitHub emails the owner if something is broken |

## What can still stop it

| Event | Effect | Fix |
|---|---|---|
| The owner's Cloudflare account closes | The site goes away | Deploy a fork, see below |
| Giphy withdraws the key or its hourly limit is reached | Backup photos instead of mood matched reactions | Set a new `GIPHY_API_KEY` in Cloudflare |
| 60 days without a commit | GitHub pauses the Monday check, not the site | Turn it back on in the Actions tab |
| A browser drops something the face tools need | Start shows an error in that browser | Update `web/vendor/` with `dev/vendor.sh` |
| A new Python version has no builds of the desktop app's packages | The desktop app does not install there | Use an older Python, or widen `requirements.txt` after testing |
| A downloaded ZIP of the desktop app | Never updates | Download it again |

Package updates are not applied automatically on purpose: with nobody watching, a fixed version that works is safer than a new one that might not.

## Run your own copy

1. Fork the repository on GitHub.
2. In Cloudflare, create a Worker from the fork (Workers and Pages, Create, Import a repository). `wrangler.toml` has the settings.
3. Add the secret `GIPHY_API_KEY` with a key from developers.giphy.com. Without it the site shows backup photos.
4. Change the address where `docs/LAUNCH.md` lists it, and the `SITE` default in `dev/health_check.py`.

## Changing things

Work on a branch and open a pull request; the checks run by themselves, and merging to `main` publishes. `docs/ARCHITECTURE.md` explains the code, `docs/TESTING.md` the tests, `docs/PET_LIBRARY.md` how to add a clip, and `docs/STATUS.md` what is unfinished.
