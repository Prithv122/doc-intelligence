"""Web app: a thin client of the API. Run with `streamlit run app/streamlit_app.py`.

Nothing here opens the index or the user store, so the interface cannot show more than
the API gives the signed-in user. Nothing is cached across sessions for the same reason.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ui_client import Api, ApiError, SignedOut, forwarding_headers
from ui_format import (
    audit_verdict,
    escape_markdown,
    hypothesis_rows,
    recall_rows,
    safe_url,
    stage_rows,
)

ARMS = {
    "hybrid_score_weighted": "Words and meaning, weighted",
    "hybrid": "Words and meaning, ranked",
    "bm25": "Words only",
    "dense": "Meaning only",
}


def api() -> Api:
    if "api" not in st.session_state:
        url = os.environ.get("DOCINTEL_API_URL", "http://127.0.0.1:8000")
        secret = os.environ.get("DOCINTEL_PROXY_SECRET")
        headers = forwarding_headers(st.context.ip_address, secret)
        st.session_state["api"] = Api(httpx.Client(base_url=url, timeout=15.0, headers=headers))
    return st.session_state["api"]


def sign_out(message: str = "") -> None:
    """Drop everything the session holds: token, account, answers and widget values."""
    keep = st.session_state.get("api")
    st.session_state.clear()
    if keep is not None:
        st.session_state["api"] = keep
    if message:
        st.session_state["flash"] = message


def sign_in_page() -> None:
    st.title("Ask the documents")
    st.write("Answers come only from documents your account is allowed to read.")
    if flash := st.session_state.pop("flash", ""):
        st.info(flash)
    with st.form("sign_in"):
        username = st.text_input("Username", key="username", max_chars=64)
        password = st.text_input("Password", type="password", key="password", max_chars=72)
        enter = st.form_submit_button("Sign in", type="primary")
        create = st.form_submit_button("Create account")
    st.caption("A new account needs a password of at least 12 characters and reads public files.")
    if not (enter or create):
        return
    if not username or not password:
        st.error("Enter a username and a password.")
        return
    try:
        if create:
            api().register(username, password)
        st.session_state["token"] = api().login(username, password)
    except ApiError as exc:
        st.error(str(exc))
        return
    st.rerun()


def sidebar(token: str) -> str:
    me = api().me(token)
    with st.sidebar:
        st.markdown(f"**{escape_markdown(me['display_name'])}**")
        groups = ", ".join(me["groups"]) or "none"
        st.caption(f"Groups: {escape_markdown(groups)}")
        page = st.radio("Page", ["Ask", "Results"], key="page")
        st.button("Sign out", key="sign_out", on_click=sign_out)
    return page


def ask_page(token: str) -> None:
    st.title("Ask")
    versions = {v["version"]: v["current"] for v in api().versions(token)}
    with st.form("ask"):
        question = st.text_area("Question", key="question", max_chars=1000, height=90)
        with st.expander("Search settings"):
            arm = st.selectbox("Search by", list(ARMS), format_func=ARMS.get, key="arm")
            k = st.slider("Passages to return", 1, 10, 5, key="k")
            version = st.selectbox(
                "Index version",
                [None, *versions],
                format_func=lambda v: "Current" if v is None else v,
                key="version",
                help="Pin a version to get the same ranking after a rebuild.",
            )
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        st.session_state.pop("reply", None)
        if not question.strip():
            st.error("Type a question first.")
            return
        with st.spinner("Searching your documents. Just after a start this can take a few minutes"):
            st.session_state["reply"] = api().query(
                token, question=question, arm=arm, k=k, version=version
            )
    if reply := st.session_state.get("reply"):
        show_reply(reply)


def show_reply(reply: dict) -> None:
    if not reply["passages"]:
        st.info(
            "**Not in the documents you can read.**\n\n"
            "Try other words, or a more specific term from the subject."
        )
        return
    if reply["answer"]:
        st.subheader("Answer")
        # Plain text: a model reading untrusted passages could write markdown images.
        st.text(reply["answer"])
    if reply["notice"]:
        st.caption(reply["notice"])
    st.subheader("Sources")
    for passage in reply["passages"]:
        with st.container(border=True):
            st.markdown(f"**\\[{int(passage['n'])}\\] {escape_markdown(passage['title'])}**")
            if passage["heading_path"]:
                st.caption(escape_markdown(" / ".join(passage["heading_path"])))
            st.text(passage["text"])
            if url := safe_url(passage["url"]):
                st.link_button("Open source page", url)
    st.caption(f"Index version {escape_markdown(reply['version'])}")


def chart(rows: list[dict], title: str, *, intervals: bool) -> None:
    from ui_charts import bar_chart, interval_chart

    # The same blue, stepped for each surface.
    dark = getattr(st.context.theme, "type", "light") == "dark"
    draw = interval_chart if intervals else bar_chart
    st.altair_chart(draw(rows, title, "#3987e5" if dark else "#2a78d6"), width="stretch")
    with st.expander("Show the numbers"):
        table = [{"Name": r["label"], title: round(r["mean"], 3)} for r in rows]
        if intervals:
            for line, r in zip(table, rows, strict=True):
                line |= {"Lower": round(r["lo"], 3), "Upper": round(r["hi"], 3)}
        st.dataframe(table, hide_index=True)


def results_page(token: str) -> None:
    st.title("Results")
    scan = api().result(token, "scan")

    st.header("What scanning costs")
    if scan is None:
        st.info("No scan study file yet. It appears here once the study has been run.")
    elif not (recall := recall_rows(scan)):
        st.warning("The scan study file does not have the expected fields.")
    else:
        st.caption("Recall at 5 by condition, with 95 % intervals. Higher is better.")
        chart(recall, "Recall at 5", intervals=True)
        if stages := stage_rows(recall):
            st.subheader("Where it is lost")
            st.caption(
                "Drop in mean recall at 5 from one condition to the next. These differences "
                "have no interval here; the tested claims below do."
            )
            chart(stages, "Recall lost", intervals=False)
        if claims := hypothesis_rows(api().result(token, "hypotheses")):
            st.subheader("Tested claims")
            st.table(claims, hide_index=True)
            st.caption("The claims and their pass rules were fixed before any score existed.")

    st.header("Access audit")
    audit = api().result(token, "acl_audit")
    if audit is None:
        st.info("No access audit file yet. It appears here once the audit has been run.")
        return
    verdict, sentence = audit_verdict(audit)
    show = {"pass": st.success, "fail": st.error, "unknown": st.warning}[verdict]
    show(f"**{verdict.capitalize()}.** {sentence}")
    st.caption("Users, groups and rules in this audit are synthetic.")


def main() -> None:
    st.set_page_config(page_title="Ask the documents", layout="centered")
    token = st.session_state.get("token")
    if not token:
        sign_in_page()
        return
    try:
        if sidebar(token) == "Ask":
            ask_page(token)
        else:
            results_page(token)
    except SignedOut as exc:
        sign_out(str(exc))
        st.rerun()
    except ApiError as exc:
        st.error(str(exc))


main()
