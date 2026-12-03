// Independent MOSS pixel-layout editor. Drafts use top-left xyxy pixel boxes.
export function createMossEditor({ onChange, onOpacityChange = () => {}, onTextHeightsChange = () => {} }) {
  const element = document.createElement("div");
  element.style.cssText = "display:flex;flex-direction:column;gap:5px;height:100%;overflow:auto;color:#ddd";
  const make = (tag, text = "") => { const el = document.createElement(tag); if (text) el.textContent = text; return el; };
  const button = (text, action) => { const b = make("button", text); b.type = "button"; b.onclick = action; return b; };
  const row = () => { const el = make("div"); el.style.cssText = "display:flex;gap:5px;align-items:center;flex-wrap:wrap"; return el; };
  const summary = make("textarea"); summary.placeholder = "Image layout prompt"; summary.style.cssText = "width:100%;max-width:100%;min-width:0;min-height:48px;box-sizing:border-box;resize:vertical;flex:none";
  const toolbar = row();
  const width = make("input"), height = make("input");
  for (const input of [width, height]) { input.type = "number"; input.min = "16"; input.step = "16"; input.style.width = "70px"; }
  const showGrid = make("input"); showGrid.type = "checkbox";
  showGrid.setAttribute("aria-label", "Show grid");
  const showImage = make("input"); showImage.type = "checkbox"; showImage.checked = true;
  showImage.setAttribute("aria-label", "Show image");
  const opacity = make("input"); opacity.type = "range"; opacity.min = "0"; opacity.max = "100"; opacity.step = "1"; opacity.value = "100";
  opacity.setAttribute("aria-label", "Image opacity"); opacity.style.cssText = "width:120px;accent-color:#ffb044";
  const opacityValue = make("span", "100%");
  const imageControls = row();
  imageControls.append(make("span", "Show image"), showImage, make("span", "Image opacity"), opacity, opacityValue);
  const canvas = make("canvas"); canvas.style.cssText = "max-width:100%;height:auto;align-self:center;background:#111;touch-action:none;cursor:crosshair;border:1px solid #555";
  const ctx = canvas.getContext("2d");
  const layerRow = row();
  layerRow.style.flexWrap = "nowrap";
  layerRow.style.minWidth = "0";
  const layer = make("select"); layer.style.flex = "1 1 0"; layer.style.minWidth = "0";
  const typeButtons = {};
  for (const k of ["object", "text"]) {
    typeButtons[k] = button(k[0].toUpperCase() + k.slice(1), () => {
      const item = draft.items[selected];
      if (!item || item.label === k) return;
      checkpoint();
      item.label = k;
      if (k === "text") item.text = item.text || "";
      else delete item.text;
      changed();
    });
  }
  const caption = make("textarea"); caption.placeholder = "Selected box description"; caption.style.cssText = "width:100%;max-width:100%;min-width:0;min-height:42px;box-sizing:border-box;resize:vertical;flex:none";
  const exactText = make("textarea"); exactText.placeholder = "Exact visible text (text boxes only)"; exactText.style.cssText = "width:100%;max-width:100%;min-width:0;min-height:35px;box-sizing:border-box;resize:vertical;flex:none";
  const textFields = {summary, caption, exactText};
  let savedTextHeights = {};
  const textResizeObserver = new ResizeObserver(() => {
    let changedHeight = false;
    for (const [name, input] of Object.entries(textFields)) {
      const height = Number.parseFloat(input.style.height);
      if (Number.isFinite(height) && height > 0 && savedTextHeights[name] !== height) {
        savedTextHeights[name] = height;
        changedHeight = true;
      }
    }
    if (changedHeight) onTextHeightsChange({...savedTextHeights});
  });
  for (const input of Object.values(textFields)) textResizeObserver.observe(input);
  let draft = empty(), selected = -1, imageUrl = "", image = null, lastText = "", drag = null, undo = [], redo = [], addMode = false;
  function empty() { return {width:1024,height:1024,bbox_coord_space:"abs",bbox_format:"xyxy",summary:{caption:""},items:[]}; }
  function closestCanvas(imageWidth, imageHeight) {
    const ratio = imageWidth / imageHeight;
    const ratios = [1, 2/3, 3/2, 3/4, 4/3, 9/16, 16/9, 21/9, 9/21];
    const nearest = ratios.reduce((best, value) => Math.abs(Math.log(value / ratio)) < Math.abs(Math.log(best / ratio)) ? value : best);
    const step = value => Math.max(16, Math.round(value / 16) * 16);
    return [step(Math.sqrt(1048576 * nearest)), step(Math.sqrt(1048576 / nearest))];
  }
  function checkShape(value) {
    if (!value || !Number.isInteger(value.width) || !Number.isInteger(value.height) || value.width < 16 || value.height < 16 || value.width > 16384 || value.height > 16384 || value.width % 16 || value.height % 16 || value.bbox_coord_space !== "abs" || value.bbox_format !== "xyxy" || !value.summary || typeof value.summary.caption !== "string" || !Array.isArray(value.items)) throw new Error("Use a valid editable abs/xyxy layout with canvas dimensions divisible by 16.");
    for (const item of value.items) {
      if (!item || !["object","character","text"].includes(item.label) || typeof item.caption !== "string" || !Array.isArray(item.bbox) || item.bbox.length !== 4 || item.bbox.some(n => typeof n !== "number" || !Number.isFinite(n)) || !(item.bbox[0] >= 0 && item.bbox[1] >= 0 && item.bbox[0] < item.bbox[2] && item.bbox[1] < item.bbox[3] && item.bbox[2] <= value.width && item.bbox[3] <= value.height)) throw new Error("Each item needs a valid label, description and box within the canvas.");
    }
  }
  function clone(v) { return JSON.parse(JSON.stringify(v)); }
  function checkpoint() { undo.push(clone(draft)); if (undo.length > 30) undo.shift(); redo = []; }
  function changed() { lastText = JSON.stringify(draft); onChange(lastText); refresh(); }
  function restore(stack, other) { if (!stack.length) return; other.push(clone(draft)); draft = stack.pop(); selected = Math.min(selected, draft.items.length - 1); changed(); }
  function refresh() {
    width.value = draft.width; height.value = draft.height;
    if (summary.value !== (draft.summary?.caption || "")) summary.value = draft.summary?.caption || "";
    layer.replaceChildren();
    draft.items.forEach((item, i) => { const displayType = item.label === "text" ? "text" : "object"; const option = make("option", `${i + 1}. ${displayType}: ${item.caption || "(untitled)"}`); option.value = String(i); layer.append(option); });
    if (selected >= draft.items.length) selected = draft.items.length - 1;
    layer.value = String(selected); const item = draft.items[selected];
    caption.disabled = !item; exactText.disabled = !item || item.label !== "text";
    updateTextAvailability();
    for (const [name, control] of Object.entries(typeButtons)) {
      control.disabled = !item;
      const active = item?.label === name || (name === "object" && item?.label === "character");
      control.setAttribute("aria-pressed", String(active));
      control.style.borderColor = active ? "#ffb044" : "#555";
    }
    if (caption.value !== (item?.caption || "")) caption.value = item?.caption || "";
    if (exactText.value !== (item?.text || "")) exactText.value = item?.text || "";
    draw();
  }
  function draw() {
    canvas.width = 800; canvas.height = Math.max(1, Math.round(800 * draft.height / draft.width));
    canvas.style.width = `${Math.max(1, Math.min(800, 280 * draft.width / draft.height))}px`;
    ctx.fillStyle = "#181818"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (showImage.checked && image?.complete && image.naturalWidth) {
      ctx.save();
      ctx.globalAlpha = Number(opacity.value) / 100;
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      ctx.restore();
    }
    if (showGrid.checked) {
      ctx.strokeStyle = "rgba(0, 220, 255, 0.8)"; ctx.lineWidth = 2; ctx.beginPath();
      for (let x = 0; x < canvas.width; x += 80) { ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); }
      for (let y = 0; y < canvas.height; y += 80) { ctx.moveTo(0, y); ctx.lineTo(canvas.width, y); }
      ctx.stroke();
    }
    const sx = canvas.width / draft.width, sy = canvas.height / draft.height;
    const drawBox = (item, i) => { const [x0,y0,x1,y1] = item.bbox; ctx.strokeStyle = i === selected ? "#ffb044" : "#eee"; ctx.lineWidth = i === selected ? 3 : 2; ctx.strokeRect(x0*sx,y0*sy,(x1-x0)*sx,(y1-y0)*sy); ctx.fillStyle = "#111c"; ctx.fillRect(x0*sx,y0*sy,26,22); ctx.fillStyle = "white"; ctx.font = "16px sans-serif"; ctx.fillText(String(i+1), x0*sx+4,y0*sy+16); if (i === selected) ctx.fillRect(x1*sx-6,y1*sy-6,12,12); };
    draft.items.forEach((item, i) => { if (i !== selected) drawBox(item, i); });
    if (draft.items[selected]) drawBox(draft.items[selected], selected);
  }
  function point(event) { const rect = canvas.getBoundingClientRect(); return [Math.max(0,Math.min(draft.width,(event.clientX-rect.left)/rect.width*draft.width)), Math.max(0,Math.min(draft.height,(event.clientY-rect.top)/rect.height*draft.height))]; }
  canvas.addEventListener("pointerdown", event => {
    event.stopPropagation(); const [x,y] = point(event);
    const item = draft.items[selected];
    const hit = !addMode && item && x >= item.bbox[0] && x <= item.bbox[2] && y >= item.bbox[1] && y <= item.bbox[3];
    if (!hit && !addMode) return;
    canvas.setPointerCapture(event.pointerId);
    checkpoint();
    if (hit) { const box = [...item.bbox]; const resize = Math.abs(x-box[2]) < draft.width*0.035 && Math.abs(y-box[3]) < draft.height*0.035; drag = {x,y,box,mode:resize?"resize":"move"}; }
    else { addMode=false; addButton.textContent="Add box"; draft.items.push({label:"object",caption:"",bbox:[x,y,x,y]}); selected = draft.items.length-1; drag = {x,y,mode:"new"}; }
    refresh();
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag || selected < 0) return; event.stopPropagation(); const [x,y] = point(event); const item = draft.items[selected];
    if (drag.mode === "new") item.bbox = [Math.min(x,drag.x),Math.min(y,drag.y),Math.max(x,drag.x),Math.max(y,drag.y)];
    else if (drag.mode === "resize") item.bbox = [drag.box[0],drag.box[1],Math.max(drag.box[0]+1,x),Math.max(drag.box[1]+1,y)];
    else { const [x0,y0,x1,y1] = drag.box; const dx=Math.max(-x0,Math.min(draft.width-x1,x-drag.x)), dy=Math.max(-y0,Math.min(draft.height-y1,y-drag.y)); item.bbox=[x0+dx,y0+dy,x1+dx,y1+dy]; }
    draw();
  });
  const finish = event => { if (!drag) return; event.stopPropagation(); if (drag.mode === "new") { const b=draft.items[selected].bbox; if (b[2]-b[0]<2 || b[3]-b[1]<2) { draft.items.splice(selected,1); selected=-1; } } drag=null; changed(); };
  canvas.addEventListener("pointerup", finish); canvas.addEventListener("pointercancel", finish);
  const reorder = delta => { const target=selected+delta; if (selected<0 || target<0 || target>=draft.items.length) return; checkpoint(); [draft.items[selected],draft.items[target]]=[draft.items[target],draft.items[selected]]; selected=target; changed(); };
  const addButton = button("Add box",()=>{addMode=true;addButton.textContent="Draw a box…";});
  toolbar.append(make("span","Canvas"),width,make("span","×"),height,addButton,button("Undo",()=>restore(undo,redo)),button("Redo",()=>restore(redo,undo)),button("Clear",()=>{checkpoint();draft.items=[];selected=-1;changed();}),make("span","Show grid"),showGrid);
  layerRow.append(layer, button("↑",()=>reorder(-1)), button("↓",()=>reorder(1)), button("Delete",()=>{if(selected>=0){checkpoint();draft.items.splice(selected,1);selected=-1;changed();}}),typeButtons.object,typeButtons.text);
  for (const control of Array.from(layerRow.children).slice(1)) control.style.flex = "none";
  element.append(summary,toolbar,imageControls,canvas,layerRow,caption,exactText);
  for (const input of element.querySelectorAll("textarea, input:not([type=checkbox]):not([type=range]), select, button")) {
    input.style.background = "#222"; input.style.color = "#ddd";
    input.style.border = "1px solid #555"; input.style.borderRadius = "4px";
    input.style.padding = "4px"; input.style.font = "12px sans-serif";
  }
  const updateTextAvailability = () => {
    exactText.style.opacity = exactText.disabled ? "0.35" : "1";
    exactText.style.cursor = exactText.disabled ? "not-allowed" : "text";
  };
  summary.addEventListener("input",()=>{draft.summary.caption=summary.value;changed();});
  caption.addEventListener("input",()=>{if(draft.items[selected]){draft.items[selected].caption=caption.value;changed();}});
  exactText.addEventListener("input",()=>{if(draft.items[selected]){draft.items[selected].text=exactText.value;changed();}});
  for (const input of [summary, caption, exactText]) input.addEventListener("focus", checkpoint);
  layer.addEventListener("change",()=>{selected=Number(layer.value);refresh();}); showGrid.addEventListener("change",draw);
  showImage.addEventListener("change", draw);
  opacity.addEventListener("input", () => { opacityValue.textContent = `${opacity.value}%`; draw(); onOpacityChange(Number(opacity.value)); });
  const changeSize = () => { const w=Number(width.value),h=Number(height.value); if(!Number.isInteger(w)||!Number.isInteger(h)||w<16||h<16||w%16||h%16){width.setCustomValidity("Dimensions must be positive multiples of 16.");width.reportValidity();width.setCustomValidity("");refresh();return;} if(draft.items.some(it=>it.bbox[2]>w||it.bbox[3]>h)){width.setCustomValidity("Boxes must remain inside the canvas. Move them before reducing its size.");width.reportValidity();width.setCustomValidity("");refresh();return;} checkpoint();draft.width=w;draft.height=h;changed(); };
  width.addEventListener("change",changeSize); height.addEventListener("change",changeSize);
  for (const eventName of ["pointerdown","pointermove","pointerup","wheel"]) element.addEventListener(eventName,event=>event.stopPropagation());
  return {element, dispose() { textResizeObserver.disconnect(); }, setTextHeights(heights) {
    savedTextHeights = {};
    for (const [name, input] of Object.entries(textFields)) {
      const height = heights?.[name];
      if (typeof height === "number" && Number.isFinite(height) && height > 0) {
        savedTextHeights[name] = height;
        input.style.height = `${height}px`;
      } else input.style.height = "";
    }
  }, setOpacity(value) {
    const parsed = Number(value);
    opacity.value = String(Number.isFinite(parsed) ? Math.max(0, Math.min(100, parsed)) : 100);
    opacityValue.textContent = `${opacity.value}%`;
    draw();
  }, setLayout(text, nextImageUrl) {
    const imageChanged = nextImageUrl !== imageUrl;
    if (nextImageUrl !== imageUrl) {
      imageUrl=nextImageUrl; image=null;
      if(imageUrl){
        const pending = new Image(); image=pending;
        pending.onload=()=>{
          if (image !== pending) return;
          if (!lastText && !draft.items.length && !draft.summary.caption) {
            [draft.width, draft.height] = closestCanvas(pending.naturalWidth, pending.naturalHeight);
          }
          refresh();
        };
        pending.onerror=()=>{ if(image === pending) { image=null; draw(); } };
        pending.src=imageUrl;
      }
    }
    if (text !== lastText) { try {const next=text?JSON.parse(text):empty();checkShape(next);draft=next;} catch {draft=empty();} lastText=text;selected=draft.items.length ? 0 : -1;undo=[];redo=[]; }
    else if (imageChanged) selected = draft.items.length ? 0 : -1;
    refresh();
  }};
}
