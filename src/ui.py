"""Bilingual HR policy interface for Aref. All actions call the real backend."""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from aref_app import ArefApplication

ASSETS = Path(__file__).resolve().parents[1] / "assets"
LABELS = {"conflict": "تعارض", "unclear": "يحتاج توضيح", "compatible": "متوافق"}
OVERALL = {"conflict": "يوجد تعارض", "needs_review": "تحتاج مراجعة الموارد البشرية",
           "no_conflict_found": "لم يُكتشف تعارض (ليس اعتماداً)"}

CSS = """<style>
.gradio-container,.dark .gradio-container,.dark{--body-background-fill:#eef1fd;--body-text-color:#17184a;
--block-background-fill:#fff;--block-border-color:#dfe3fa;--block-label-background-fill:#efeaff;
--block-label-text-color:#4b2fc9;--block-title-text-color:#4b2fc9;--block-info-text-color:#565a86;
--input-background-fill:#fff;--input-border-color:#d5daf6;--background-fill-primary:#fff;
--background-fill-secondary:#f5f6ff;--border-color-primary:#dfe3fa;--button-secondary-background-fill:#fff;
--button-secondary-text-color:#17184a;--button-primary-background-fill:linear-gradient(95deg,#3563f0,#8b37e8);
--button-primary-text-color:#fff;--button-primary-background-fill-hover:linear-gradient(95deg,#2c55d8,#7a2bd0);--color-accent:#6d3ae0;--checkbox-background-color-selected:#6d3ae0;--checkbox-border-color-selected:#6d3ae0;--block-radius:18px}
.gradio-container{background:linear-gradient(135deg,#f3f5ff,#e9e6fd)!important;max-width:100%!important;
font-family:'IBM Plex Sans Arabic',Tahoma,sans-serif!important;color:#17184a}
#side{background:linear-gradient(175deg,#0b1450,#171766 60%,#43209a);border-radius:22px;padding:18px;
max-width:270px;min-width:220px!important;text-align:center}
#side button{background:transparent;color:#fff;border:0;justify-content:flex-start;box-shadow:none}
#side button.primary{background:linear-gradient(95deg,#4556f5,#8b37e8)}
.brand{color:#fff;font-size:26px;font-weight:800}.brand small{display:block;color:#5ff0e6;font-size:13px}
#side img{width:150px;margin:12px auto;border-radius:18px}
.hero{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:10px 20px}
.hero h1{font-size:34px;margin:0;color:#17184a}.hero h2{margin:4px 0;color:#5b32d6;font-size:24px}
.hero img{width:200px;border-radius:24px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.stat{padding:16px;border-radius:18px;color:#fff}.stat b{display:block;font-size:30px}
.item{background:#fff;color:#17184a;border:1px solid #dfe3fa;border-inline-start:6px solid #14b8a6;
border-radius:16px;padding:14px 16px;margin:10px 0;direction:rtl;text-align:right;line-height:1.8}
.item.conflict{border-inline-start-color:#e11d74}.item.unclear{border-inline-start-color:#f59e0b}
.item h3,.item h4,.item p{color:#17184a!important;margin:4px 0}
.item blockquote{background:#f2efff;border:0;border-radius:10px;padding:8px 12px;margin:6px 0;color:#2b1d7a}
.badge{display:inline-block;background:#efeaff;color:#4b2fc9;border-radius:20px;padding:0 10px;margin-inline-start:8px}
.bubble{padding:12px 16px;border-radius:16px;margin:8px 0;white-space:pre-wrap;color:#17184a;background:#fff}
.bubble.me{background:linear-gradient(95deg,#e4e9ff,#f0e2ff);margin-inline-start:18%}
.brand,#side .brand small{color:#fff!important}#side .brand small{color:#5ff0e6!important}.stat,.stat b{color:#fff!important}
@media(max-width:760px){#side{max-width:100%}.hero img{display:none}.hero h1{font-size:26px}}
</style>"""


def _img(name: str) -> str:
    path = ASSETS / name
    if not path.exists():
        return ""
    return f'<img alt="روبوت عارف" src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}">'


def _e(value: Any) -> str:
    return escape(str(value or "—"))


def _record(app: ArefApplication, policy_id: str) -> str:
    """The policy exactly as stored: text, scope, conditions and exceptions."""
    p = app.policy_by_id.get(policy_id)
    if not p:
        return f"<p>رقم سياسة غير معروف: {_e(policy_id)}</p>"
    return (f"<h4>{_e(policy_id)} | {_e(p['title'])}</h4><blockquote>{_e(p['original_text'])}</blockquote>"
            f"<p><b>النطاق:</b> {_e(p['scope'])}</p><p><b>الشروط:</b> {_e(p['conditions'])}</p>"
            f"<p><b>الاستثناءات:</b> {_e(p['exceptions'])}</p>")


def _card(item: dict[str, Any], title: str, body: str) -> str:
    kind = item.get("relationship") if item.get("relationship") in LABELS else "unclear"
    checked = "الاقتباس متحقق منه" if item.get("verified") else "غير متحقق، راجعه يدوياً"
    question = item.get("clarification_needed")
    return (f'<div class="item {kind}"><h3>{_e(title)}<span class="badge">{LABELS[kind]}</span>'
            f'<span class="badge">{checked}</span></h3><p><b>السبب:</b> {_e(item.get("explanation"))}</p>'
            f'<p><b>الشروط والاستثناءات حسب التحليل:</b> {_e(item.get("conditions_and_exceptions"))}</p>'
            + (f"<p><b>المطلوب توضيحه:</b> {_e(question)}</p>" if question else "") + body + "</div>")


def _review_html(app: ArefApplication, result: dict[str, Any]) -> str:
    order = {"conflict": 0, "unclear": 1, "compatible": 2}
    findings = sorted(result["findings"], key=lambda f: order.get(f.get("relationship"), 1))
    out = [f'<div class="item"><h3>النتيجة: {OVERALL.get(result["overall_assessment"], "تحتاج مراجعة")}</h3>'
           f'<p>اكتملت {result["completed_comparisons"]} من {result["expected_comparisons"]} مقارنة.</p></div>']
    if result.get("replacing_policy_id"):
        out.append('<div class="item"><h3>السياسة قبل التعديل</h3>' + _record(app, result["replacing_policy_id"]) + "</div>")
    for f in findings:
        quote = f'<p><b>البند المستشهد به:</b></p><blockquote>{_e(f.get("evidence_quote"))}</blockquote>'
        card = _card(f, f.get("policy_id"), quote + "<details><summary>السجل الكامل للسياسة</summary>"
                     + _record(app, f.get("policy_id")) + "</details>")
        out.append(f"<details><summary>متوافق: {_e(f.get('policy_id'))}</summary>{card}</details>"
                   if f.get("relationship") == "compatible" and f.get("verified") else card)
    return "".join(out)


def _audit_html(app: ArefApplication, audit: dict[str, Any] | None) -> str:
    if not audit or "comparisons" not in audit:
        return '<div class="item"><h3>لم يُشغّل التدقيق بعد</h3><p>وافق على التنبيه ثم ابدأ التدقيق.</p></div>'
    done = "مكتمل" if audit["status"] == "complete" else "غير مكتمل"
    head = (f'<div class="item"><h3>التدقيق {done}</h3><p>اكتملت {audit["completed_comparisons"]} من '
            f'{audit["expected_comparisons"]} مقارنة.</p></div>')

    def pair(r: dict[str, Any]) -> str:
        a, b = r.get("policy_a_id"), r.get("policy_b_id")
        body = (f'<p><b>البندان المستشهد بهما:</b></p><blockquote>{_e(r.get("evidence_a"))}</blockquote>'
                f'<blockquote>{_e(r.get("evidence_b"))}</blockquote><details><summary>السجلان الكاملان</summary>'
                f'{_record(app, a)}{_record(app, b)}</details>')
        return _card(r, f"{a} و {b}", body)

    conflicts = [pair(r) for r in audit["potential_conflicts"]]
    others = [pair(r) for r in audit["unclear_findings"] if r.get("relationship") != "conflict"]
    extra = f"<details><summary>حالات تحتاج مراجعة ({len(others)})</summary>{''.join(others)}</details>" if others else ""
    return head + "".join(conflicts) + extra


def build_ui(app: ArefApplication) -> gr.Blocks:
    """Build the frontend around an initialized backend instance."""
    choices = [(f"{p['policy_id']} · {p['title']}", p["policy_id"]) for p in app.active_policies]
    first = choices[0][1] if choices else None

    def home() -> str:
        audit = app.load_saved_audit() or {}
        found = len(audit["potential_conflicts"]) if audit.get("status") == "complete" else (
            len(audit.get("potential_conflicts") or []) or "—")
        stats = [("سياسة سارية", len(app.active_policies), "#3563f0"), ("تعارض محتمل", found, "#c0268a"),
                 ("مسودة بانتظار الاعتماد", len(app.get_drafts()), "#0f8f86")]
        return '<div class="cards">' + "".join(
            f'<div class="stat" style="background:{c}"><b>{v}</b>{k}</div>' for k, v, c in stats) + "</div>"

    with gr.Blocks(title="Aref | عارف", fill_width=True) as demo:
        gr.HTML(CSS)
        with gr.Row():
            with gr.Column(scale=1, elem_id="side"):
                gr.HTML('<div class="brand">AREF | عارف<small>مساعد سياسات الموارد البشرية</small></div>')
                names = ["الرئيسية", "السياسات الحالية والتعارضات", "فحص سياسة جديدة أو معدّلة",
                         "مكتبة السياسات", "اسأل عارف"]
                nav = [gr.Button(n, variant="primary" if i == 0 else "secondary") for i, n in enumerate(names)]
                gr.HTML(_img("robot_side.png"))
            with gr.Column(scale=4):
                gr.HTML('<div class="hero"><div><h1>Your smart HR policy assistant</h1>'
                        '<h2>مساعدك الذكي لمراجعة سياسات الموارد البشرية</h2>'
                        '<p>نموذج تعليمي ببيانات افتراضية. لا تدخل بيانات موظفين حقيقية، والنتائج لا تعني الاعتماد.</p></div>'
                        + _img("robot_hero.png") + "</div>")

                with gr.Column(visible=True) as page_home:
                    stats = gr.HTML(home())
                    with gr.Row():
                        go_audit = gr.Button("راجع السياسات الحالية", variant="primary")
                        go_review = gr.Button("افحص سياسة جديدة أو معدّلة", variant="primary")

                with gr.Column(visible=False) as page_audit:
                    gr.Markdown("## مراجعة السياسات الحالية واكتشاف التعارضات", rtl=True)
                    agree = gr.Checkbox(label="أعلم أن التدقيق الكامل يرسل 38 طلباً إلى Gemini لمقارنة 190 زوجاً")
                    audit_button = gr.Button("ابدأ التدقيق الكامل", variant="primary")
                    audit_view = gr.HTML(_audit_html(app, app.load_saved_audit()))

                    def run_audit(ok, progress=gr.Progress()):
                        if not ok:
                            gr.Warning("وافق على التنبيه أولاً.")
                            return gr.update()
                        try:
                            return _audit_html(app, app.run_full_audit(progress=progress))
                        except Exception as exc:
                            return f'<div class="item unclear">تعذر التدقيق: {_e(exc)}</div>'
                    audit_button.click(run_audit, agree, audit_view)

                with gr.Column(visible=False) as page_review:
                    gr.Markdown("## فحص سياسة جديدة أو معدّلة", rtl=True)
                    kind = gr.Radio(["سياسة جديدة", "تعديل سياسة قائمة"], value="سياسة جديدة", label="نوع الطلب")
                    target = gr.Dropdown(choices=choices, value=None, label="السياسة المراد تعديلها", visible=False)
                    title = gr.Textbox(label="عنوان المقترح (اختياري)", rtl=True)
                    wording = gr.Textbox(label="النص الكامل للسياسة المقترحة", lines=6, rtl=True)
                    review_button = gr.Button("افحص التعارض", variant="primary")
                    review_view = gr.HTML()
                    review_id = gr.State(None)
                    save_button = gr.Button("تأكيد وحفظ كمسودة بانتظار الاعتماد")
                    saved = gr.Markdown(rtl=True)
                    kind.change(lambda k: gr.update(visible=k != "سياسة جديدة", value=None), kind, target)

                    def run_review(k, t, name, text):
                        if not (text or "").strip():
                            return "<div class='item unclear'>اكتب نص السياسة أولاً.</div>", None, ""
                        if k != "سياسة جديدة" and not t:
                            return "<div class='item unclear'>اختر السياسة المراد تعديلها.</div>", None, ""
                        full = f"{name.strip()}\n{text.strip()}" if (name or "").strip() else text
                        try:
                            result = app.review_proposal(full, replacing_policy_id=t if k != "سياسة جديدة" else None)
                        except Exception as exc:
                            return f"<div class='item unclear'>تعذر الفحص: {_e(exc)}</div>", None, ""
                        return _review_html(app, result), result["review_id"], ""
                    review_button.click(run_review, [kind, target, title, wording], [review_view, review_id, saved])
                    # A changed proposal must be reviewed again before it can be saved.
                    for field in (kind, target, title, wording):
                        field.change(lambda: (None, ""), None, [review_id, saved])

                    def save(rid):
                        if not rid:
                            return "افحص السياسة قبل الحفظ."
                        try:
                            draft = app.save_draft(rid, confirmed=True)
                        except Exception as exc:
                            return f"لم تُحفظ المسودة: {exc}"
                        return f"حُفظت المسودة `{draft['draft_id']}` بانتظار اعتماد الموارد البشرية."
                    save_button.click(save, review_id, saved)

                with gr.Column(visible=False) as page_library:
                    gr.Markdown("## مكتبة السياسات", rtl=True)
                    query = gr.Textbox(label="بحث دلالي", rtl=True)
                    search_button = gr.Button("ابحث", variant="primary")
                    found_view = gr.HTML()
                    chosen = gr.Dropdown(choices=choices, value=first, label="عرض سياسة")
                    detail = gr.HTML(f'<div class="item">{_record(app, first)}</div>')
                    chosen.change(lambda i: f'<div class="item">{_record(app, i)}</div>', chosen, detail)

                    def search(q):
                        try:
                            return "".join(f'<div class="item">{_record(app, p["policy_id"])}</div>'
                                           for p in app.list_policies(q)) if q.strip() else ""
                        except Exception as exc:
                            return f'<div class="item unclear">البحث غير متاح: {_e(exc)}</div>'
                    search_button.click(search, query, found_view)

                with gr.Column(visible=False) as page_chat:
                    gr.Markdown("## تحدث مع عارف", rtl=True)
                    chat = gr.HTML('<div class="bubble">أهلاً، اسألني عن أي سياسة موارد بشرية.</div>')
                    question = gr.Textbox(label="سؤالك", placeholder="اسأل عارف…", rtl=True)
                    ask = gr.Button("إرسال", variant="primary")

                    def reply(message, history):
                        if not (message or "").strip():
                            return history, message
                        answer, calls = app.agent(message)
                        meta = f"المصادر: {', '.join(answer.sources) or 'لا يوجد'}"
                        if answer.needs_person:
                            meta += " | يحتاج مراجعة الموارد البشرية"
                        tools = ", ".join(c["name"] for c in calls) or "لا يوجد"
                        return (history + f'<div class="bubble me" dir="auto">{_e(message)}</div>'
                                f'<div class="bubble" dir="auto">{_e(answer.answer)}\n\n{_e(meta)}\nالأدوات: {_e(tools)}</div>'), ""
                    ask.click(reply, [question, chat], [chat, question])
                    question.submit(reply, [question, chat], [chat, question])

        pages = [page_home, page_audit, page_review, page_library, page_chat]

        def show(index):
            return lambda: ([gr.update(visible=i == index) for i in range(5)]
                            + [gr.update(variant="primary" if i == index else "secondary") for i in range(5)])
        for i, button in enumerate(nav):
            button.click(show(i), None, pages + nav)
        go_audit.click(show(1), None, pages + nav)
        go_review.click(show(2), None, pages + nav)
        nav[0].click(home, None, stats)
        demo.load(home, None, stats)

    return demo
