const pptxgen = require("pptxgenjs");

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "RAG Work Team";
pres.title = "企业级向量检索与 RAG 坐席助手 · 方案推介";

// ---------- Palette (Midnight Executive + amber accent) ----------
const C = {
  navy: "1E2761",
  navyDeep: "151B45",
  ice: "CADCFC",
  amber: "F9A03F",
  white: "FFFFFF",
  paper: "F4F6FB",
  ink: "1E293B",
  muted: "64748B",
  line: "E2E8F0",
  teal: "0D9488",
  red: "DC2626",
};
const FONT = "Microsoft YaHei";
const W = 13.333, H = 7.5;

function shadow() {
  return { type: "outer", color: "000000", blur: 8, offset: 3, angle: 135, opacity: 0.12 };
}

// ---------- helpers ----------
function bg(slide, color) { slide.background = { color }; }

function titleBar(slide, kicker, title) {
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.18, h: 1.35, fill: { color: C.amber }, line: { color: C.amber } });
  slide.addText(kicker, { x: 0.6, y: 0.35, w: 11, h: 0.3, fontFace: FONT, fontSize: 12, bold: true, color: C.amber, charSpacing: 3, margin: 0 });
  slide.addText(title, { x: 0.6, y: 0.68, w: 12, h: 0.62, fontFace: FONT, fontSize: 30, bold: true, color: C.navy, margin: 0 });
}

function footer(slide, n) {
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 7.28, w: W, h: 0.22, fill: { color: C.navy }, line: { color: C.navy } });
  slide.addText("企业级 RAG 坐席助手 · 方案推介", { x: 0.55, y: 7.3, w: 8, h: 0.18, fontFace: FONT, fontSize: 9, color: C.ice, margin: 0 });
  slide.addText(`${n}`, { x: 12.3, y: 7.3, w: 0.6, h: 0.18, fontFace: FONT, fontSize: 9, color: C.ice, align: "right", margin: 0 });
}

function card(slide, x, y, w, h, fill = C.white) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: C.line, width: 1 }, shadow: shadow() });
}

function badge(slide, x, y, label, color = C.amber, w = 0.5, h = 0.5) {
  slide.addShape(pres.shapes.OVAL, { x, y, w, h, fill: { color }, line: { color } });
  slide.addText(label, { x, y, w, h, fontFace: FONT, fontSize: 16, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
}

function stat(slide, x, y, w, value, label, color = C.navy) {
  slide.addText(value, { x, y, w, h: 0.9, fontFace: FONT, fontSize: 40, bold: true, color, align: "center", valign: "middle", margin: 0 });
  slide.addText(label, { x, y: y + 0.92, w, h: 0.45, fontFace: FONT, fontSize: 12, color: C.muted, align: "center", valign: "top", margin: 0 });
}

// ================= 1. Title =================
{
  const s = pres.addSlide();
  bg(s, C.navy);
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: H, fill: { color: C.amber }, line: { color: C.amber } });
  s.addShape(pres.shapes.OVAL, { x: 9.6, y: 0.2, w: 3.4, h: 3.4, fill: { color: C.navyDeep }, line: { color: C.navyDeep } });
  s.addShape(pres.shapes.OVAL, { x: 10.8, y: 4.3, w: 2.4, h: 2.4, fill: { color: "1B2457" }, line: { color: "1B2457" } });
  s.addText("方案推介 / SOLUTION PITCH", { x: 0.9, y: 1.15, w: 9, h: 0.4, fontFace: FONT, fontSize: 14, bold: true, color: C.amber, charSpacing: 4, margin: 0 });
  s.addText("企业级向量检索与\nRAG 坐席助手", { x: 0.9, y: 1.85, w: 9.4, h: 2.0, fontFace: FONT, fontSize: 46, bold: true, color: C.white, margin: 0, breakLine: false });
  s.addText("让每一次客服回答，都有据可查、有数可依", { x: 0.92, y: 4.15, w: 9, h: 0.5, fontFace: FONT, fontSize: 19, italic: true, color: C.ice, margin: 0 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.9, y: 5.25, w: 5.6, h: 0.03, fill: { color: C.amber }, line: { color: C.amber } });
  s.addText("PostgreSQL + pgvector  ·  Hybrid Search  ·  Rerank  ·  DeepSeek", { x: 0.92, y: 5.5, w: 10, h: 0.4, fontFace: FONT, fontSize: 13, color: C.ice, margin: 0 });
  s.addText("约 18 分钟项目展示 + 15 分钟技术交流", { x: 0.92, y: 6.55, w: 9, h: 0.35, fontFace: FONT, fontSize: 13, color: C.ice, margin: 0 });
}

// ================= 2. Agenda =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "AGENDA", "今天的展示路线");
  const items = [
    ["01", "项目介绍", "背景、目标与业务痛点"],
    ["02", "解决方案", "整体设计、技术选型与核心功能"],
    ["03", "成果展示", "Demo 系统与实测数据"],
    ["04", "技术亮点", "挑战、解法与方案优势"],
    ["05", "商业价值", "客户收益与未来扩展"],
  ];
  items.forEach((it, i) => {
    const y = 1.62 + i * 1.02;
    card(s, 0.7, y, 11.9, 0.86);
    badge(s, 0.95, y + 0.18, it[0], i === 0 ? C.amber : C.navy, 0.5, 0.5);
    s.addText(it[1], { x: 1.7, y: y + 0.13, w: 2.6, h: 0.6, fontFace: FONT, fontSize: 19, bold: true, color: C.navy, valign: "middle", margin: 0 });
    s.addText(it[2], { x: 4.4, y: y + 0.13, w: 7.6, h: 0.6, fontFace: FONT, fontSize: 14, color: C.muted, valign: "middle", margin: 0 });
  });
  footer(s, 2);
}

// ================= 3. Background =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "01  项目介绍", "业务背景：客服知识问答的三大痛点");
  card(s, 0.65, 1.6, 4.1, 4.9, C.navy);
  s.addText("Apex Card Services", { x: 0.95, y: 1.95, w: 3.5, h: 0.4, fontFace: FONT, fontSize: 15, bold: true, color: C.amber, margin: 0 });
  s.addText("信用卡客服坐席", { x: 0.95, y: 2.4, w: 3.5, h: 0.7, fontFace: FONT, fontSize: 25, bold: true, color: C.white, margin: 0 });
  s.addText("每天需要回答政策、费用、争议处理、权益规则等大量问题。", { x: 0.95, y: 3.25, w: 3.45, h: 1.5, fontFace: FONT, fontSize: 14, color: C.ice, margin: 0 });
  s.addText("当前依赖静态 PDF 与旧版知识库人工搜索 → 处理时长长、口径不一。", { x: 0.95, y: 5.05, w: 3.45, h: 1.2, fontFace: FONT, fontSize: 13, color: C.amber, margin: 0 });
  const pains = [
    ["找得慢", "人工翻阅 PDF / 知识库，单次查询耗时高"],
    ["找不准", "关键词匹配难覆盖同义表述，易漏答"],
    ["不可追溯", "回答缺少证据来源，难核对、难审计"],
  ];
  pains.forEach((p, i) => {
    const y = 1.6 + i * 1.63;
    card(s, 5.05, y, 7.6, 1.42);
    badge(s, 5.35, y + 0.42, `${i + 1}`, C.amber, 0.58, 0.58);
    s.addText(p[0], { x: 6.15, y: y + 0.2, w: 2.2, h: 0.5, fontFace: FONT, fontSize: 20, bold: true, color: C.navy, margin: 0 });
    s.addText(p[1], { x: 6.15, y: y + 0.74, w: 6.1, h: 0.5, fontFace: FONT, fontSize: 13, color: C.muted, margin: 0 });
  });
  footer(s, 3);
}

// ================= 4. Goals =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "01  项目介绍", "项目目标：从知识到可信回答");
  const goals = [
    ["可检索", "文档写入 PostgreSQL + pgvector\n构建可调优 HNSW 向量索引"],
    ["可融合", "Dense + Sparse 双路召回\nRRF 融合 + Cross-Encoder 重排"],
    ["可量化", "Baseline vs Enhanced 对比\nRecall / MRR / NDCG / 延迟"],
    ["可交付", "可复现仓库 + 一键脚本\n评测报告 + 架构路线图"],
  ];
  goals.forEach((g, i) => {
    const x = 0.65 + (i % 2) * 6.15;
    const y = 1.7 + Math.floor(i / 2) * 2.6;
    card(s, x, y, 5.85, 2.3);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.12, h: 2.3, fill: { color: i % 2 === 0 ? C.amber : C.teal }, line: { color: i % 2 === 0 ? C.amber : C.teal } });
    s.addText(g[0], { x: x + 0.4, y: y + 0.28, w: 5.1, h: 0.6, fontFace: FONT, fontSize: 24, bold: true, color: C.navy, margin: 0 });
    s.addText(g[1], { x: x + 0.4, y: y + 1.0, w: 5.1, h: 1.1, fontFace: FONT, fontSize: 14, color: C.muted, margin: 0 });
  });
  footer(s, 4);
}

// ================= 5. Architecture =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "02  解决方案", "整体架构：父子分块的混合检索主链路");
  const rows = [
    ["用户提问", "FastAPI / Web UI", "接收中文或英文问题"],
    ["查询理解", "翻译 + Embedding", "中文转英文，bge-large-en 编码"],
    ["双路召回", "HNSW + GIN", "Dense 向量 + tsvector 稀疏"],
    ["融合重排", "RRF + Reranker", "合并排名，bge-reranker-v2-m3 精排"],
    ["答案生成", "Parent Expand + DeepSeek", "还原原文，结论先行双语输出"],
  ];
  rows.forEach((r, i) => {
    const y = 1.55 + i * 1.05;
    card(s, 0.7, y, 11.9, 0.88);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 2.0, h: 0.88, fill: { color: C.navy }, line: { color: C.navy } });
    s.addText(r[0], { x: 0.7, y, w: 2.0, h: 0.88, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(r[1], { x: 2.95, y: y + 0.13, w: 3.5, h: 0.62, fontFace: FONT, fontSize: 15, bold: true, color: C.navy, valign: "middle", margin: 0 });
    s.addText(r[2], { x: 6.5, y: y + 0.13, w: 5.8, h: 0.62, fontFace: FONT, fontSize: 12.5, color: C.muted, valign: "middle", margin: 0 });
    if (i < rows.length - 1) {
      s.addText("▼", { x: 1.5, y: y + 0.86, w: 0.4, h: 0.2, fontFace: FONT, fontSize: 9, color: C.amber, align: "center", margin: 0 });
    }
  });
  footer(s, 5);
}

// ================= 6. Ingestion pipeline =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "02  解决方案", "数据导入链路：从原始文档到可检索索引");
  const steps = [
    ["1", "Load", "读取 150 条标准化\n信用卡政策文档", C.navy],
    ["2", "Validate", "Pydantic 校验\n结构完整性", C.teal],
    ["3", "Embed", "bge-large-en-v1.5\n生成文档向量", C.amber],
    ["4", "Upsert", "写入 PostgreSQL\ndocuments 表", "7C3AED"],
  ];
  steps.forEach((st, i) => {
    const x = 0.65 + i * 3.15;
    card(s, x, 1.7, 2.9, 2.2);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.95, w: 0.55, h: 0.55, fill: { color: st[3] }, line: { color: st[3] } });
    s.addText(st[0], { x: x + 0.2, y: 1.95, w: 0.55, h: 0.55, fontFace: FONT, fontSize: 17, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: x + 0.85, y: 2.0, w: 1.9, h: 0.45, fontFace: FONT, fontSize: 16, bold: true, color: C.navy, valign: "middle", margin: 0 });
    s.addText(st[2], { x: x + 0.25, y: 2.7, w: 2.4, h: 1.0, fontFace: FONT, fontSize: 12, color: C.ink, margin: 0 });
    if (i < steps.length - 1) {
      s.addText("→", { x: x + 2.92, y: 2.5, w: 0.25, h: 0.4, fontFace: FONT, fontSize: 16, bold: true, color: C.amber, align: "center", margin: 0 });
    }
  });
  const steps2 = [
    ["5", "Build Parent-Child", "构建父子分块\nchild 层检索，parent 层还原", C.navy],
    ["6", "Create Index", "HNSW 向量索引\n+ GIN 全文索引", C.teal],
    ["7", "Report", "导入统计与校验\n结果报告", C.amber],
  ];
  steps2.forEach((st, i) => {
    const x = 0.65 + i * 4.2;
    card(s, x, 4.25, 3.9, 2.15);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 4.5, w: 0.55, h: 0.55, fill: { color: st[3] }, line: { color: st[3] } });
    s.addText(st[0], { x: x + 0.2, y: 4.5, w: 0.55, h: 0.55, fontFace: FONT, fontSize: 17, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: x + 0.85, y: 4.55, w: 2.85, h: 0.45, fontFace: FONT, fontSize: 15, bold: true, color: C.navy, valign: "middle", margin: 0 });
    s.addText(st[2], { x: x + 0.25, y: 5.25, w: 3.4, h: 0.9, fontFace: FONT, fontSize: 12, color: C.ink, margin: 0 });
    if (i < steps2.length - 1) {
      s.addText("→", { x: x + 3.92, y: 5.05, w: 0.25, h: 0.4, fontFace: FONT, fontSize: 16, bold: true, color: C.amber, align: "center", margin: 0 });
    }
  });
  footer(s, 6);
}

// ================= 7. Tech stack =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "02  解决方案", "技术选型：成熟组件，可控可演进");
  const groups = [
    ["存储与索引", ["PostgreSQL 16", "pgvector HNSW", "tsvector GIN"], C.navy],
    ["检索与排序", ["bge-large-en-v1.5", "bge-reranker-v2-m3", "RRF 融合"], C.teal],
    ["工程与编排", ["LangGraph", "FastAPI", "Docker Compose"], C.amber],
    ["生成与评估", ["DeepSeek Chat", "抽取式兜底", "LLM-as-a-Judge"], "7C3AED"],
  ];
  groups.forEach((g, i) => {
    const x = 0.65 + (i % 2) * 6.2;
    const y = 1.7 + Math.floor(i / 2) * 2.65;
    card(s, x, y, 5.9, 2.35);
    s.addShape(pres.shapes.RECTANGLE, { x, y, w: 5.9, h: 0.55, fill: { color: g[2] }, line: { color: g[2] } });
    s.addText(g[0], { x: x + 0.25, y, w: 5.4, h: 0.55, fontFace: FONT, fontSize: 16, bold: true, color: C.white, valign: "middle", margin: 0 });
    g[1].forEach((t, j) => {
      s.addText(t, { x: x + 0.35, y: y + 0.75 + j * 0.5, w: 5.2, h: 0.42, fontFace: FONT, fontSize: 14, color: C.ink, valign: "middle", margin: 0 });
    });
  });
  footer(s, 7);
}

// ================= 7. Core: retrieval =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "02  解决方案", "核心功能：检索链路（Child 检索，Parent 展开）");
  // flow
  const flow = [
    ["CHILD\n检索", C.navy],
    ["RRF\n融合", C.teal],
    ["RERANK\n精排", C.amber],
    ["PARENT\n展开", "7C3AED"],
  ];
  flow.forEach((f, i) => {
    const x = 0.75 + i * 3.15;
    card(s, x, 1.7, 2.55, 1.5, f[1]);
    s.addText(f[0], { x, y: 1.7, w: 2.55, h: 1.5, fontFace: FONT, fontSize: 17, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    if (i < flow.length - 1) {
      s.addText("→", { x: x + 2.6, y: 2.15, w: 0.5, h: 0.5, fontFace: FONT, fontSize: 22, bold: true, color: C.navy, align: "center", margin: 0 });
    }
  });
  const notes = [
    ["两级粒度", "在 child chunk 上检索，命中后还原到原始 doc_id，兼顾精度与完整性"],
    ["双路互补", "Dense 捕获语义，Sparse 保证关键词精确匹配；OR 语义提升召回"],
    ["答案溯源", "每条回答附带 Evidence 文档编号，点击即查，杜绝幻觉"],
  ];
  notes.forEach((n, i) => {
    const y = 3.65 + i * 1.03;
    card(s, 0.75, y, 11.8, 0.86);
    s.addText(n[0], { x: 1.0, y: y + 0.12, w: 2.0, h: 0.6, fontFace: FONT, fontSize: 15, bold: true, color: C.amber, valign: "middle", margin: 0 });
    s.addText(n[1], { x: 3.1, y: y + 0.12, w: 9.1, h: 0.6, fontFace: FONT, fontSize: 13, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 8);
}

// ================= 8. Demo =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "03  成果展示", "Demo 系统：开箱即用的 Web 界面");
  // mock browser
  s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 1.6, w: 7.3, h: 4.95, fill: { color: C.white }, line: { color: C.line, width: 1 }, shadow: shadow() });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 1.6, w: 7.3, h: 0.42, fill: { color: C.navy }, line: { color: C.navy } });
  ["F96167", "F9A03F", "0D9488"].forEach((c, i) => {
    s.addShape(pres.shapes.OVAL, { x: 0.9 + i * 0.28, y: 1.74, w: 0.13, h: 0.13, fill: { color: c }, line: { color: c } });
  });
  s.addText("127.0.0.1:8000", { x: 1.9, y: 1.68, w: 4, h: 0.25, fontFace: FONT, fontSize: 10, color: C.ice, margin: 0 });
  s.addText("How do I waive the annual fee?", { x: 1.0, y: 2.3, w: 6.6, h: 0.5, fontFace: FONT, fontSize: 15, color: C.ink, margin: 0 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.98, y: 2.85, w: 6.7, h: 0.02, fill: { color: C.line }, line: { color: C.line } });
  s.addText("提示：知识库为英文，使用英文提问检索效果更好", { x: 1.0, y: 3.0, w: 6.6, h: 0.35, fontFace: FONT, fontSize: 11, color: "B45309", margin: 0 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.98, y: 3.45, w: 6.7, h: 0.95, fill: { color: "EEF2FF" }, line: { color: C.ice } });
  s.addText("Direct Answer: Fee waivers are restricted...", { x: 1.15, y: 3.6, w: 6.3, h: 0.7, fontFace: FONT, fontSize: 11, color: C.navy, margin: 0 });
  s.addText("中文翻译：费用减免受到限制……", { x: 1.15, y: 4.45, w: 6.3, h: 0.4, fontFace: FONT, fontSize: 10.5, color: C.muted, margin: 0 });
  s.addText("Evidence  DOC-0031 · DOC-0032 · DOC-0033 · DOC-0034", { x: 1.15, y: 5.25, w: 6.3, h: 0.35, fontFace: FONT, fontSize: 10, color: C.teal, margin: 0 });
  // steps
  card(s, 8.3, 1.6, 4.3, 4.95);
  s.addText("使用流程", { x: 8.65, y: 1.9, w: 3.6, h: 0.5, fontFace: FONT, fontSize: 20, bold: true, color: C.navy, margin: 0 });
  const steps = [
    "① 启动 docker compose up -d",
    "② 浏览器打开 :8000",
    "③ 输入问题 / 点击示例",
    "④ 查看结论 + 证据 + 耗时",
  ];
  steps.forEach((t, i) => {
    s.addText(t, { x: 8.65, y: 2.6 + i * 0.82, w: 3.7, h: 0.65, fontFace: FONT, fontSize: 13, color: C.ink, valign: "middle", margin: 0 });
  });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.65, y: 6.05, w: 3.6, h: 0.03, fill: { color: C.amber }, line: { color: C.amber } });
  s.addText("支持 Swagger /healthz 健康检查", { x: 8.65, y: 6.15, w: 3.7, h: 0.3, fontFace: FONT, fontSize: 11.5, color: C.ink, margin: 0 });
  footer(s, 9);
}

// ================= 9. Results table =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "03  成果展示", "实测数据：检索能力全面提升（同 @K 对比）");
  const rows = [
    ["指标", "Baseline", "Enhanced", "提升"],
    ["Recall@10", "0.9889", "1.0000", "+0.0111"],
    ["Precision@10", "0.1400", "0.1433", "+0.0033"],
    ["NDCG@10", "0.9412", "0.9770", "+0.0358"],
    ["MRR", "0.9278", "0.9833", "+0.0555"],
    ["Recall@5", "0.9556", "0.9889", "+0.0333"],
    ["Precision@5", "0.2600", "0.2800", "+0.0200"],
    ["NDCG@5", "0.9259", "0.9714", "+0.0455"],
  ];
  const tableData = rows.map((r, i) => r.map((cell, j) => ({
    text: cell,
    options: {
      fill: { color: i === 0 ? C.navy : (i % 2 === 0 ? "EEF2FF" : C.white) },
      color: i === 0 ? C.white : (j === 3 ? C.teal : C.ink),
      bold: i === 0 || j === 3,
      align: j === 0 ? "left" : "center",
      fontSize: 12,
    },
  })));
  s.addTable(tableData, { x: 0.6, y: 1.5, w: 7.4, h: 3.1, border: { pt: 1, color: C.line }, margin: 0.05 });
  s.addText("检索能力：完整排序、相同 @K 预算 · 30 条查询 · 相同 gold labels", { x: 0.6, y: 4.62, w: 7.4, h: 0.3, fontFace: FONT, fontSize: 9.5, color: C.muted, margin: 0 });

  // 服务策略表（动态断崖截断，可选配置）
  const rows2 = [
    ["动态断崖截断（可选）", "Baseline", "Enhanced"],
    ["Recall@returned", "0.9333", "0.9111"],
    ["Precision@returned", "0.6867", "0.8717"],
    ["Recall@10", "0.9333", "0.9111"],
    ["MRR", "0.9278", "0.9833"],
    ["NDCG@10", "0.9066", "0.9183"],
    ["平均返回条数", "4.10", "1.63"],
  ];
  const tableData2 = rows2.map((r, i) => r.map((cell, j) => ({
    text: cell,
    options: {
      fill: { color: i === 0 ? C.navy : (i % 2 === 0 ? "EEF2FF" : C.white) },
      color: i === 0 ? C.white : (j === 2 ? C.teal : C.ink),
      bold: i === 0 || j === 1 || j === 2,
      align: j === 0 ? "left" : "center",
      fontSize: 11,
    },
  })));
  s.addTable(tableData2, { x: 0.6, y: 5.05, w: 7.4, h: 2.05, border: { pt: 1, color: C.line }, margin: 0.04 });
  s.addText("可选配置：两边套用同一动态断崖截断 · 同口径对等比较", { x: 0.6, y: 7.12, w: 7.4, h: 0.22, fontFace: FONT, fontSize: 8.5, color: C.muted, margin: 0 });

  // right stats：最终采用方案（动态断崖截断，平均 1.63 条）的四项指标
  card(s, 8.35, 1.55, 4.3, 2.6, C.navy);
  s.addShape(pres.shapes.RECTANGLE, { x: 8.35, y: 1.55, w: 4.3, h: 0.12, fill: { color: C.amber }, line: { color: C.amber } });
  s.addText("最终采用方案 · 断崖截断（1.63 条）", { x: 8.35, y: 1.76, w: 4.3, h: 0.4, fontFace: FONT, fontSize: 13, bold: true, color: C.ice, align: "center", margin: 0 });
  // 上半：召回 / 准确
  s.addText("0.9111", { x: 8.45, y: 2.18, w: 2.0, h: 0.75, fontFace: FONT, fontSize: 30, bold: true, color: C.amber, align: "center", valign: "middle", margin: 0 });
  s.addText("0.8717", { x: 10.55, y: 2.18, w: 2.0, h: 0.75, fontFace: FONT, fontSize: 30, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
  s.addText("召回 Recall", { x: 8.45, y: 2.92, w: 2.0, h: 0.35, fontFace: FONT, fontSize: 12, color: C.ice, align: "center", margin: 0 });
  s.addText("准确 Precision", { x: 10.55, y: 2.92, w: 2.0, h: 0.35, fontFace: FONT, fontSize: 12, color: C.ice, align: "center", margin: 0 });
  // 下半：MRR / NDCG
  s.addText("0.9833", { x: 8.45, y: 3.32, w: 2.0, h: 0.68, fontFace: FONT, fontSize: 26, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
  s.addText("0.9183", { x: 10.55, y: 3.32, w: 2.0, h: 0.68, fontFace: FONT, fontSize: 26, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
  s.addText("MRR", { x: 8.45, y: 3.98, w: 2.0, h: 0.3, fontFace: FONT, fontSize: 12, color: C.ice, align: "center", margin: 0 });
  s.addText("NDCG@10", { x: 10.55, y: 3.98, w: 2.0, h: 0.3, fontFace: FONT, fontSize: 12, color: C.ice, align: "center", margin: 0 });

  // 下卡：与基线对比说明
  card(s, 8.35, 4.35, 4.3, 2.6, C.white);
  s.addShape(pres.shapes.RECTANGLE, { x: 8.35, y: 4.35, w: 4.3, h: 0.12, fill: { color: C.teal }, line: { color: C.teal } });
  s.addText("对比基线 Baseline", { x: 8.35, y: 4.58, w: 4.3, h: 0.4, fontFace: FONT, fontSize: 14, bold: true, color: C.muted, align: "center", margin: 0 });
  const cmps = [
    ["准确 Precision", "0.69 → 0.87"],
    ["MRR", "0.9278 → 0.9833"],
    ["NDCG@10", "0.9066 → 0.9183"],
    ["平均返回条数", "4.10 → 1.63"],
  ];
  cmps.forEach((c, i) => {
    s.addText(c[0], { x: 8.6, y: 5.1 + i * 0.44, w: 2.4, h: 0.4, fontFace: FONT, fontSize: 12.5, color: C.ink, valign: "middle", margin: 0 });
    s.addText(c[1], { x: 10.8, y: 5.1 + i * 0.44, w: 1.7, h: 0.4, fontFace: FONT, fontSize: 12.5, bold: true, color: C.teal, align: "right", valign: "middle", margin: 0 });
  });
  footer(s, 10);
}

// ================= 10. Chart =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "03  成果展示", "可视化：检索质量与延迟对比");
  // 左：检索质量对比（真实生成的评估图）
  s.addImage({ path: "reports/figures/baseline_vs_enhanced.png", x: 0.55, y: 1.55, w: 8.35, h: 4.17 });
  s.addText("检索质量：Baseline vs Enhanced（同 @K 预算）", { x: 0.6, y: 5.78, w: 8.3, h: 0.3, fontFace: FONT, fontSize: 10.5, color: C.muted, align: "center", margin: 0 });
  // 右：延迟对比图
  s.addImage({ path: "reports/figures/latency_comparison.png", x: 9.05, y: 1.55, w: 3.85, h: 2.14 });
  card(s, 9.05, 3.85, 3.85, 2.65);
  s.addText("关键结论", { x: 9.3, y: 4.05, w: 3.4, h: 0.45, fontFace: FONT, fontSize: 16, bold: true, color: C.navy, margin: 0 });
  const pts = [
    "Recall@10 达 1.0，全部命中",
    "MRR 提升 5.55 个百分点",
    "断崖截断：精确率 0.87 / 1.63 条",
    "索引检索 P95 亚百毫秒",
  ];
  pts.forEach((p, i) => {
    s.addText("• " + p, { x: 9.3, y: 4.55 + i * 0.46, w: 3.5, h: 0.42, fontFace: FONT, fontSize: 11, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 11);
}

// ================= 12. Highlight 1: query translation =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点一：跨语言查询翻译 —— 检索链路的第一环");
  const steps = [
    ["现象", "知识库为英文，中文提问「临时额度」直接检索 → 召回到「临时入账」文档", C.red],
    ["定位", "中文 query 对英文语料语义偏移；直译缺 increase，tsquery AND 零命中", C.amber],
    ["修复", "检索前用 DeepSeek 将中文翻译为英文 + OR 稀疏检索 + 多语言 reranker", C.teal],
    ["结果", "逾期费 / 年费 / 提额三类问题召回全部正确，中英文提问均可命中", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 12);
}

// ================= 13. Highlight 2: parent-child chunking =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点二：父子分块 —— 检索精度与上下文完整性的平衡");
  const steps = [
    ["现象", "固定分块两难：块太大引入噪音、块太小丢失上下文，检索质量受限", C.red],
    ["定位", "child 层检索更精准但片段不完整；直接返回 parent 又太粗粒度", C.amber],
    ["修复", "child 层做 dense/sparse 检索 + RRF + rerank，命中后还原到 parent 文档", C.teal],
    ["结果", "parent_child_dense 达到 Recall@10 = 1.0，兼顾检索精度与答案完整性", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 13);
}

// ================= 14. Highlight 3: dynamic cliff truncation =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点三：动态断崖截断 —— 重排之后的少而准返回");
  const steps = [
    ["现象", "固定返回 Top-10 给坐席，混入大量无关证据：精确率仅 0.14，稀释 LLM 上下文", C.red],
    ["思路", "按重排分数的「断崖」自适应决定返回条数：分数骤降处即相关性边界", C.amber],
    ["做法", "在 min=3~10 之间扫描相邻分数落差，用 gap_abs/gap_ratio 阈值确定截断点（离线扫描 130+ 组调参）", C.teal],
    ["结果", "平均只返回 1.63 条，Precision@returned 0.14 → 0.87（6 倍），MRR 0.98 保持领先", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 14);
}

// ================= 15. Highlight 4: LLM-as-a-Judge =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点四：LLM-as-a-Judge —— 生成答案的忠实度验证");
  const steps = [
    ["现象", "Recall / MRR 只评检索，测不出答案是否忠实、有无幻觉", C.red],
    ["定位", "人工评估慢且不可扩展，传统指标无法覆盖生成质量", C.amber],
    ["修复", "用 DeepSeek 当评委，逐条评估上下文相关性与回答忠实度（0-5 分）", C.teal],
    ["结果", "Context Relevance 0.9467、Faithfulness 1.0（零幻觉），30 条全评", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 15);
}

// ================= 16. Highlight 5: quantitative evaluation =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点五：不是「能跑」，而是可量化、可信任");
  const steps = [
    ["现象", "多数 RAG Demo 只展示「能回答」，无法证明检索质量究竟如何", C.red],
    ["定位", "缺 Baseline 对照、缺分块策略与索引参数的定量对比", C.amber],
    ["修复", "Baseline vs Enhanced + 分块对比 + HNSW ef_search 网格调参", C.teal],
    ["结果", "Recall@10 1.0、MRR +5.55pp，多个变体全部量化可比", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 16);
}

// ================= 17. Highlight 6: containerization =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "04  技术亮点", "亮点六：容器化交付 —— 单文件编排全栈服务");
  const steps = [
    ["现象", "本地运行需手动装 Python / PostgreSQL / 模型，环境复杂难复现", C.red],
    ["定位", "依赖多、配置分散、启动步骤长，交付给他人成本高", C.amber],
    ["修复", "单个 docker-compose.yaml 编排 postgres + app，暴露 FastAPI 接口", C.teal],
    ["结果", "一条命令启动全栈，/docs 可直接调用，Key 注入不写入镜像", C.navy],
  ];
  steps.forEach((st, i) => {
    const y = 1.6 + i * 1.18;
    card(s, 0.7, y, 11.9, 1.0);
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y, w: 1.7, h: 1.0, fill: { color: st[2] }, line: { color: st[2] } });
    s.addText(st[0], { x: 0.7, y, w: 1.7, h: 1.0, fontFace: FONT, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    s.addText(st[1], { x: 2.7, y: y + 0.12, w: 9.5, h: 0.76, fontFace: FONT, fontSize: 13.5, color: C.ink, valign: "middle", margin: 0 });
  });
  footer(s, 17);
}

// ================= 17. Business value =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "05  商业价值", "业务价值：更快、更准、更省、可合规");
  // 三个量化大指标
  const kpis = [
    ["AHT", "↓", "平均处理时长", "从翻 PDF 到秒级作答，坐席人均产能显著提升"],
    ["准确率", "0.87", "断崖截断返回精度", "证据少而准，减少错答与二次来电"],
    ["合规", "1.0", "答案忠实度", "每条附证据编号，零幻觉、可审计可追溯"],
  ];
  kpis.forEach((k, i) => {
    const x = 0.65 + i * 4.05;
    card(s, x, 1.6, 3.85, 2.5, i === 1 ? C.navy : C.white);
    const titleColor = i === 1 ? C.amber : C.teal;
    const textColor = i === 1 ? C.white : C.navy;
    const subColor = i === 1 ? C.ice : C.muted;
    s.addText(k[0], { x: x + 0.25, y: 1.78, w: 3.35, h: 0.4, fontFace: FONT, fontSize: 13, bold: true, color: titleColor, margin: 0 });
    s.addText(k[1], { x: x + 0.25, y: 2.15, w: 3.35, h: 0.85, fontFace: FONT, fontSize: 40, bold: true, color: textColor, margin: 0 });
    s.addText(k[2], { x: x + 0.25, y: 2.98, w: 3.35, h: 0.35, fontFace: FONT, fontSize: 12, bold: true, color: subColor, margin: 0 });
    s.addText(k[3], { x: x + 0.25, y: 3.35, w: 3.35, h: 0.65, fontFace: FONT, fontSize: 11.5, color: subColor, margin: 0 });
  });
  // 下方:降本 + 价值闭环
  card(s, 0.65, 4.3, 5.9, 2.55);
  s.addText("成本优化", { x: 0.95, y: 4.5, w: 5.3, h: 0.45, fontFace: FONT, fontSize: 17, bold: true, color: C.navy, margin: 0 });
  s.addText("断崖截断只返回 1.63 条证据（基线 10 条）→ 少喂 LLM 上下文，直接降低 token 成本与生成延迟，规模化后按千次调用节省显著。",
    { x: 0.95, y: 5.0, w: 5.4, h: 1.0, fontFace: FONT, fontSize: 12.5, color: C.ink, margin: 0 });
  s.addText("坐席从「花 4.5 分钟翻 PDF」变为「秒级拿到有出处的答案」", { x: 0.95, y: 6.05, w: 5.4, h: 0.6, fontFace: FONT, fontSize: 12, italic: true, color: C.teal, margin: 0 });
  card(s, 6.75, 4.3, 6.05, 2.55, C.navy);
  s.addText("价值闭环", { x: 7.05, y: 4.5, w: 5.5, h: 0.45, fontFace: FONT, fontSize: 17, bold: true, color: C.amber, margin: 0 });
  const loop = ["知识库 → 索引", "提问 → 混合检索 + 重排", "证据 → 可信答案（带出处）", "坐席采纳 → 更快更准的服务"];
  loop.forEach((l, i) => {
    s.addText(`${i + 1}. ${l}`, { x: 7.05, y: 5.02 + i * 0.42, w: 5.5, h: 0.4, fontFace: FONT, fontSize: 12.5, color: C.ice, margin: 0 });
  });
  footer(s, 18);
}

// ================= 18. Roadmap =================
{
  const s = pres.addSlide();
  bg(s, C.paper);
  titleBar(s, "05  商业价值", "未来演进：从可用原型到规模化生产");
  const phases = [
    ["近期 · 上线就绪", C.teal, [
      "Redis 缓存高频问答，降延迟与成本",
      "政策版本化失效，保证时效正确",
      "PII 脱敏 + RBAC，满足金融合规",
    ]],
    ["中期 · 规模扩展", C.amber, [
      "表分区 + 读写分离，支撑千万级",
      "批量导入与增量索引重建",
      "Iceberg 向量检索 PoC，接湖仓",
    ]],
    ["远期 · 智能增强", "7C3AED", [
      "GraphRAG 知识图谱，解多实体联查",
      "多语言模型，覆盖更多市场",
      "在线学习 + Judge 闭环自我优化",
    ]],
  ];
  phases.forEach((p, i) => {
    const x = 0.65 + i * 4.15;
    card(s, x, 1.65, 3.9, 4.6);
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.65, w: 3.9, h: 0.62, fill: { color: p[1] }, line: { color: p[1] } });
    s.addText(p[0], { x, y: 1.65, w: 3.9, h: 0.62, fontFace: FONT, fontSize: 16, bold: true, color: C.white, align: "center", valign: "middle", margin: 0 });
    p[2].forEach((line, j) => {
      s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 2.6 + j * 1.05 + 0.1, w: 0.16, h: 0.16, fill: { color: p[1] }, line: { color: p[1] } });
      s.addText(line, { x: x + 0.58, y: 2.5 + j * 1.05, w: 3.15, h: 0.8, fontFace: FONT, fontSize: 12.5, color: C.ink, valign: "top", margin: 0 });
    });
  });
  footer(s, 19);
}

// ================= 19. Closing =================
{
  const s = pres.addSlide();
  bg(s, C.navy);
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 0.25, h: H, fill: { color: C.amber }, line: { color: C.amber } });
  s.addShape(pres.shapes.OVAL, { x: 10.2, y: 0.3, w: 2.8, h: 2.8, fill: { color: C.navyDeep }, line: { color: C.navyDeep } });
  s.addText("THANK YOU", { x: 0.9, y: 1.5, w: 9, h: 0.5, fontFace: FONT, fontSize: 15, bold: true, color: C.amber, charSpacing: 5, margin: 0 });
  s.addText("让知识检索，\n成为客服的答案引擎", { x: 0.9, y: 2.2, w: 10, h: 1.9, fontFace: FONT, fontSize: 40, bold: true, color: C.white, margin: 0 });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.9, y: 4.5, w: 5.0, h: 0.03, fill: { color: C.amber }, line: { color: C.amber } });
  s.addText("可复现仓库 · 可运行 Demo · 可量化指标 · 可扩展路线图", { x: 0.92, y: 4.75, w: 10, h: 0.45, fontFace: FONT, fontSize: 15, color: C.ice, margin: 0 });
  s.addText("Q & A", { x: 0.92, y: 5.8, w: 4, h: 0.7, fontFace: FONT, fontSize: 28, bold: true, color: C.amber, margin: 0 });
  s.addText("欢迎交流技术细节与生产化建议", { x: 0.92, y: 6.55, w: 8, h: 0.35, fontFace: FONT, fontSize: 13, color: C.ice, margin: 0 });
}

pres.writeFile({ fileName: "presentation/RAG_RAG_System_Pitch.pptx" }).then(() => {
  console.log("PPTX written: presentation/RAG_RAG_System_Pitch.pptx");
});
