import { createApp } from './app.js';
import { AutoSegmenter, IsnetSegmenter } from './background.js';
import { LeafModel } from './model.js';
import { BG_MODEL_PATH, CLIENT_DIST, MODEL_DIR } from './paths.js';

const isProd = process.env.NODE_ENV === 'production';
const PORT = Number(process.env.PORT ?? 3000);

async function main() {
  console.log(`[server] Loading model from ${MODEL_DIR} …`);
  const model = await LeafModel.load(MODEL_DIR);
  console.log(`[server] Model: ${model.meta.model}, ${model.numClasses} classes, input ${model.width}×${model.height}`);

  const isnet = await IsnetSegmenter.load(BG_MODEL_PATH);
  if (isnet) {
    console.log(`[server] Background removal: AI (ISNet) from ${BG_MODEL_PATH}, color-based as fallback`);
  } else {
    console.warn(
      `[server] Background removal: ISNet weights not found at ${BG_MODEL_PATH}. ` +
        'Only the color-based method is available. Run "npm run setup:bg-model" to install the AI method.',
    );
  }

  const app = createApp(model, {
    staticDir: isProd ? CLIENT_DIST : null,
    segmenters: isnet ? { ai: new AutoSegmenter(isnet) } : {},
  });
  app.listen(PORT, () => {
    const mode = isProd ? 'production (API + frontend)' : 'development (API only)';
    console.log(`[server] Running in ${mode} mode: http://localhost:${PORT}`);
  });
}

main().catch((err) => {
  console.error('[server] Failed to start the server:', err);
  process.exit(1);
});
