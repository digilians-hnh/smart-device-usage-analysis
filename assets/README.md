# assets/

Static images used by the app and README.

- `actipulse_logo.png` — **not present in this checkout.** The app degrades
  gracefully without it (`app/app.py` checks `LOGO_PATH.exists()` and falls
  back to a 🔥 emoji / plain header), but drop your logo file here, named
  exactly `actipulse_logo.png`, to restore branding. No code changes needed.
- `screenshots/` — README screenshots. Add PNGs here and reference them from
  the root `README.md`'s Screenshots section.
