"use client";

import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const COURSE = "mit-18.06-s10";

type Citation = {
  n: number;
  chunk_id: string;
  source_type: "video" | "pdf";
  title: string;
  url: string;
  lecture: string | null;
  start_sec: number | null;
  page: number | null;
  youtube_id: string | null;
  snippet: string;
};

type LectureOption = { lecture: string; title: string };

type Msg =
  | { role: "user"; text: string }
  | {
      role: "assistant";
      text: string;
      question?: string; // what this replies to, so a clarification can re-ask it
      status?: "answered" | "clarify" | "off_topic";
      options?: LectureOption[];
      answerable?: boolean;
      citations?: Citation[];
      requestId?: string;
      cached?: boolean;
      degraded?: boolean;
      error?: boolean;
      feedback?: 1 | -1;
    };

const EXAMPLES = [
  "Why is AᵀA always symmetric?",
  "How do I find eigenvalues?",
  "आइगेनवैल्यू क्या होते हैं?",
  "¿Qué es el espacio nulo?",
];

function fmt(s: number) {
  const t = Math.floor(s);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const sec = String(t % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

// "[2]" in the answer -> a link we intercept to seek the player
function linkCitations(text: string) {
  return text.replace(/\[(\d+)\]/g, (_, n) => `[\\[${n}\\]](#cite-${n})`);
}

export default function Home() {
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [video, setVideo] = useState<{ id: string; start: number; title: string; play: boolean } | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [msgs]);

  // play = true only for an explicit click; answers just cue the video, paused
  function open(c: Citation, play = true) {
    if (c.source_type === "video" && c.youtube_id && c.start_sec != null) {
      setVideo({ id: c.youtube_id, start: Math.floor(c.start_sec), title: c.title, play });
    } else {
      window.open(c.url, "_blank", "noopener");
    }
  }

  // Recent turns let the server resolve follow-ups ("what is it?"); lectures cited in
  // the last answer are where the next question most likely points.
  function context() {
    const ok = msgs.filter((m) => !(m.role === "assistant" && m.error));
    const history = ok.slice(-6).map((m) => ({ role: m.role, text: m.text.slice(0, 2000) }));
    const lastAnswer = [...ok].reverse().find((m) => m.role === "assistant" && m.status === "answered");
    const lectures =
      lastAnswer && lastAnswer.role === "assistant"
        ? [...new Set((lastAnswer.citations ?? []).map((c) => c.lecture).filter((l): l is string => !!l))].slice(0, 5)
        : [];
    return { history, context_lectures: lectures };
  }

  async function ask(q: string, focus?: LectureOption) {
    q = q.trim();
    if (!q || busy) return;
    setInput("");
    setBusy(true);
    const ctx = context();
    setMsgs((m) => [...m, { role: "user", text: focus ? `${focus.title}: ${q}` : q }]);
    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question: q, course_id: COURSE, ...ctx, focus_lecture: focus?.lecture ?? null }),
      });
      const d = await res.json();
      let msg: Msg;
      if (res.ok) {
        msg = {
          role: "assistant",
          text: d.answer,
          question: q,
          status: d.status,
          options: d.clarify_options,
          answerable: d.answerable,
          citations: d.citations,
          requestId: d.request_id,
          cached: d.cached,
          degraded: d.meta?.retrieval_mode === "keyword",
        };
        const first = (d.citations as Citation[]).find((c) => c.source_type === "video");
        if (first && !video) open(first, false);
      } else if (res.status === 429) {
        msg = { role: "assistant", text: `You're asking quickly! Try again in ${d.retry_after_s}s.`, error: true };
      } else if (res.status === 422) {
        msg = { role: "assistant", text: "Please ask a question between 2 and 500 characters.", error: true };
      } else {
        msg = { role: "assistant", text: d.error ?? "Something went wrong. Please try again.", error: true };
      }
      setMsgs((m) => [...m, msg]);
    } catch {
      setMsgs((m) => [
        ...m,
        { role: "assistant", text: "Can't reach the server. It may be waking up (free hosting); try again in ~30s.", error: true },
      ]);
    } finally {
      setBusy(false);
    }
  }

  async function rate(i: number, rating: 1 | -1) {
    const m = msgs[i];
    if (m.role !== "assistant" || !m.requestId || m.feedback) return;
    setMsgs((all) => all.map((x, j) => (j === i ? { ...x, feedback: rating } : x)));
    fetch(`${API}/feedback`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ request_id: m.requestId, rating }),
    }).catch(() => {});
  }

  return (
    <main className="mx-auto flex h-screen w-full max-w-7xl flex-col gap-4 p-4 lg:flex-row">
      {/* Chat */}
      <section className="flex min-h-0 flex-1 flex-col rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-zinc-950">
        <header className="border-b border-zinc-200 px-5 py-3 dark:border-zinc-800">
          <h1 className="text-lg font-semibold">LectureLens</h1>
          <p className="text-sm text-zinc-500">
            Ask anything about MIT 18.06 Linear Algebra, in any language. Answers cite the exact lecture moment or page.
          </p>
        </header>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {msgs.length === 0 && (
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((e) => (
                <button
                  key={e}
                  onClick={() => ask(e)}
                  className="rounded-full border border-zinc-300 px-3 py-1.5 text-sm hover:bg-zinc-100 dark:border-zinc-700 dark:hover:bg-zinc-900"
                >
                  {e}
                </button>
              ))}
            </div>
          )}

          {msgs.map((m, i) =>
            m.role === "user" ? (
              <div key={i} className="ml-auto w-fit max-w-[85%] rounded-2xl bg-blue-600 px-4 py-2 text-white">
                {m.text}
              </div>
            ) : (
              <div key={i} className="max-w-[95%] space-y-2">
                <div
                  className={`prose prose-sm max-w-none rounded-2xl px-4 py-3 dark:prose-invert ${
                    m.error ? "bg-amber-50 text-amber-900 dark:bg-amber-950 dark:text-amber-200" : "bg-zinc-100 dark:bg-zinc-900"
                  }`}
                >
                  <ReactMarkdown
                    remarkPlugins={[remarkMath]}
                    rehypePlugins={[rehypeKatex]}
                    components={{
                      a: ({ href, children }) => {
                        const n = href?.startsWith("#cite-") ? Number(href.slice(6)) : null;
                        const c = n != null ? m.citations?.find((x) => x.n === n) : undefined;
                        if (n != null)
                          return (
                            <button
                              onClick={() => c && open(c)}
                              title={c ? c.title : undefined}
                              className="mx-0.5 rounded bg-blue-100 px-1 text-xs font-medium text-blue-700 hover:bg-blue-200 dark:bg-blue-900 dark:text-blue-200"
                            >
                              {n}
                            </button>
                          );
                        return <a href={href} target="_blank" rel="noopener">{children}</a>;
                      },
                    }}
                  >
                    {m.answerable ? linkCitations(m.text) : m.text}
                  </ReactMarkdown>
                </div>

                {m.status === "clarify" && !!m.options?.length && (
                  <div className="flex flex-wrap gap-2">
                    {m.options.map((o) => (
                      <button
                        key={o.lecture}
                        onClick={() => m.question && ask(m.question, o)}
                        disabled={busy}
                        className="rounded-full border border-blue-300 px-3 py-1.5 text-sm text-blue-700 hover:bg-blue-50 disabled:opacity-50 dark:border-blue-800 dark:text-blue-300 dark:hover:bg-blue-950"
                      >
                        {o.title}
                      </button>
                    ))}
                  </div>
                )}

                {!!m.citations?.length && (
                  <ul className="space-y-1 text-sm">
                    {m.citations.map((c) => (
                      <li key={c.n}>
                        <button onClick={() => open(c)} className="text-left text-blue-700 hover:underline dark:text-blue-300">
                          <span className="font-medium">[{c.n}]</span> {c.title}{" "}
                          <span className="text-zinc-500">
                            {c.source_type === "video" && c.start_sec != null ? `▶ ${fmt(c.start_sec)}` : `p. ${c.page}`}
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}

                {m.requestId && (
                  <div className="flex items-center gap-3 text-xs text-zinc-500">
                    <button
                      onClick={() => rate(i, 1)}
                      disabled={!!m.feedback}
                      aria-label="Helpful"
                      className={m.feedback === 1 ? "text-green-600" : "hover:text-zinc-900 dark:hover:text-zinc-100"}
                    >
                      👍
                    </button>
                    <button
                      onClick={() => rate(i, -1)}
                      disabled={!!m.feedback}
                      aria-label="Not helpful"
                      className={m.feedback === -1 ? "text-red-600" : "hover:text-zinc-900 dark:hover:text-zinc-100"}
                    >
                      👎
                    </button>
                    {m.feedback && <span>Thanks for the feedback</span>}
                    {m.cached && <span>· cached</span>}
                    {m.degraded && <span>· keyword search only (semantic search temporarily unavailable)</span>}
                  </div>
                )}
              </div>
            ),
          )}
          {busy && <div className="animate-pulse text-sm text-zinc-500">Searching lectures and notes…</div>}
          <div ref={endRef} />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            ask(input);
          }}
          className="flex gap-2 border-t border-zinc-200 p-3 dark:border-zinc-800"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            maxLength={500}
            placeholder="Ask about the lectures…"
            className="flex-1 rounded-lg border border-zinc-300 bg-transparent px-3 py-2 outline-none focus:border-blue-500 dark:border-zinc-700"
          />
          <button
            disabled={busy || !input.trim()}
            className="rounded-lg bg-blue-600 px-4 py-2 font-medium text-white disabled:opacity-50"
          >
            Ask
          </button>
        </form>
      </section>

      {/* Video */}
      <aside className="flex w-full flex-col gap-2 lg:w-[46%]">
        <div className="aspect-video w-full overflow-hidden rounded-xl bg-zinc-900">
          {video ? (
            <iframe
              key={`${video.id}-${video.start}-${video.play}`}
              className="h-full w-full"
              src={`https://www.youtube-nocookie.com/embed/${video.id}?start=${video.start}${video.play ? "&autoplay=1" : ""}`}
              title={video.title}
              allow="autoplay; encrypted-media; picture-in-picture"
              allowFullScreen
            />
          ) : (
            <div className="flex h-full items-center justify-center p-6 text-center text-sm text-zinc-400">
              Click a citation to jump to that moment in the lecture.
            </div>
          )}
        </div>
        {video && (
          <p className="text-sm text-zinc-600 dark:text-zinc-400">
            {video.title} · from {fmt(video.start)}
          </p>
        )}
        <p className="mt-auto text-xs text-zinc-400">
          Course content: MIT OpenCourseWare 18.06 (Gilbert Strang), CC BY-NC-SA 4.0.
        </p>
      </aside>
    </main>
  );
}
