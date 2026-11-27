import { useEffect, useRef, useState } from "react";

const welcome = {
  role: "assistant",
  content: "Hi! I’m ready to help. What would you like to talk about?",
};

export default function App() {
  const [messages, setMessages] = useState([welcome]);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  async function sendMessage(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || isSending) return;
    const nextMessages = [...messages, { role: "user", content: text }];
    setMessages(nextMessages);
    setDraft("");
    setError("");
    setIsSending(true);
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: nextMessages }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Something went wrong.");
      setMessages((current) => [...current, { role: "assistant", content: data.message }]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsSending(false);
    }
  }

  return (
    <main className="app-shell">
      <section className="chat-card" aria-label="Chat">
        <header><div><p className="eyebrow">AI ASSISTANT</p><h1>Chat with us</h1></div><button onClick={() => { setMessages([welcome]); setError(""); }} type="button">New chat</button></header>
        <div className="messages" aria-live="polite">
          {messages.map((message, index) => <article className={`message ${message.role}`} key={`${message.role}-${index}`}><span>{message.role === "assistant" ? "AI" : "You"}</span><p>{message.content}</p></article>)}
          {isSending && <article className="message assistant"><span>AI</span><p className="typing">Thinking<span>.</span><span>.</span><span>.</span></p></article>}
          <div ref={bottomRef} />
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <form onSubmit={sendMessage}><label className="sr-only" htmlFor="message">Your message</label><textarea id="message" value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(event); } }} placeholder="Message the assistant..." rows="1" disabled={isSending} /><button className="send" disabled={!draft.trim() || isSending} aria-label="Send message" type="submit">↑</button></form>
      </section>
    </main>
  );
}
