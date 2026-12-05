/* Shared logical canvas sizing. CSS pixels determine labels and plot geometry;
 * the backing store uses devicePixelRatio. Keep this independent of lab maths. */
function prepareCanvas(canvas) {
  const initialWidth = Number(canvas.dataset.chartWidth || canvas.getAttribute('width'));
  const initialHeight = Number(canvas.dataset.chartHeight || canvas.getAttribute('height'));
  canvas.dataset.chartWidth = initialWidth;
  canvas.dataset.chartHeight = initialHeight;
  const width = Math.max(220, Math.round(canvas.getBoundingClientRect().width || initialWidth));
  const height = Math.max(235, Math.round(width * initialHeight / initialWidth));
  const dpr = Math.max(1, window.devicePixelRatio || 1);
  canvas.style.height = `${height}px`;
  const backingWidth = Math.round(width * dpr), backingHeight = Math.round(height * dpr);
  if (canvas.width !== backingWidth) canvas.width = backingWidth;
  if (canvas.height !== backingHeight) canvas.height = backingHeight;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(backingWidth / width, 0, 0, backingHeight / height, 0, 0);
  canvas.dataset.logicalWidth = width;
  canvas.dataset.logicalHeight = height;
  canvas.dataset.labelFontPx = 12;
  return {ctx, W: width, H: height};
}
function chartTickIndices(count, plotWidth, minSpacing = 36) {
  const stride = Math.max(1, Math.ceil((count - 1) / Math.max(1, Math.floor(plotWidth / minSpacing))));
  return new Set(Array.from({length: count}, (_, i) => i).filter(i => i % stride === 0));
}
function redrawOnResize(draw) {
  let frame = null;
  window.addEventListener('resize', () => {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => { frame = null; draw(); });
  });
}
