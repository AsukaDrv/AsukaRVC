"""Visual identity for the classic Gradio UI.

The palette mirrors ``ui/webui/assets/styles.css`` (dark background, violet
accent) so both interfaces feel like the same product.
"""

import gradio as gr

APP_CSS = """
.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
}

/* Header ---------------------------------------------------------------- */
.asuka-header {
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; flex-wrap: wrap;
  padding: 16px 20px; margin: 8px 0 14px;
  border-radius: 14px;
  border: 1px solid var(--border-color-primary);
  background: linear-gradient(135deg, rgba(124, 92, 255, 0.18), rgba(124, 92, 255, 0.02));
}
.asuka-brand { display: flex; align-items: center; gap: 12px; }
.asuka-logo {
  width: 40px; height: 40px; border-radius: 11px;
  display: grid; place-items: center;
  background: linear-gradient(135deg, #7c5cff, #b18cff);
  color: #fff; font-weight: 800; font-size: 19px;
  box-shadow: 0 6px 20px rgba(124, 92, 255, 0.35);
}
.asuka-title { margin: 0; font-size: 1.25rem; font-weight: 700; }
.asuka-sub { margin: 0; font-size: 0.82rem; opacity: 0.7; }
.asuka-pill {
  font-size: 0.72rem; font-weight: 600; padding: 3px 10px;
  border-radius: 999px; border: 1px solid rgba(124, 92, 255, 0.45);
  color: #b8a4ff; background: rgba(124, 92, 255, 0.12);
}

/* Tabs ------------------------------------------------------------------ */
.tab-wrapper button, button[role="tab"] {
  font-weight: 600 !important;
}

/* Section titles inside accordions ------------------------------------- */
.gr-accordion-title, .label-wrap { font-weight: 600 !important; }

/* Primary action: make Generate the obvious next step ------------------- */
#generate-btn {
  min-height: 48px;
  font-size: 1rem !important;
  font-weight: 700 !important;
}
#ai-cover-output {
  border-radius: 14px;
}

/* Keyboard focus visible everywhere ------------------------------------- */
button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible {
  outline: 2px solid #b8a4ff !important;
  outline-offset: 2px;
}

@media (max-width: 720px) {
  .asuka-header { padding: 12px 14px; }
}
"""


def build_theme():
    """Violet accent on a neutral dark-friendly base."""
    return gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="indigo",
        neutral_hue="slate",
        radius_size="lg",
    )


def build_header(zero_gpu: bool = False) -> str:
    """HTML header shown at the top of the classic UI."""
    pill = '<span class="asuka-pill">ZeroGPU</span>' if zero_gpu else ""
    return f"""
<div class="asuka-header">
  <div class="asuka-brand">
    <div class="asuka-logo">A</div>
    <div>
      <h1 class="asuka-title">AsukaRVC</h1>
      <p class="asuka-sub">AI song covers with custom RVC voice models</p>
    </div>
  </div>
  <div>{pill}</div>
</div>
"""
