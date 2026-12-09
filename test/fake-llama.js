// Stand-in for llama-server: /health after 1.5s and a streaming /v1/chat/completions with reasoning + timings.
import http from 'node:http';
const port = process.argv[process.argv.indexOf('--port') + 1];
console.log('fake llama-server args:', process.argv.slice(2).join(' '));
const t0 = Date.now();
http.createServer((req, res) => {
  if (req.url === '/health') { res.statusCode = Date.now() - t0 > 1500 ? 200 : 503; return res.end('{}'); }
  let body = '';
  req.on('data', (c) => (body += c));
  req.on('end', () => {
    if (req.url === '/completion') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ timings: { predicted_n: JSON.parse(body).n_predict, predicted_per_second: 42.5, prompt_per_second: 310.2 } }));
    }
    const think = JSON.parse(body || '{}').chat_template_kwargs?.enable_thinking;
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    const parts = [...(think ? ['The user greets me. ', 'Reply politely.'].map((reasoning_content) => ({ reasoning_content })) : []),
      ...['Hello! ', 'I am **Qwenor**.\n\n```js\nconsole.log("hi")\n```\n'].map((content) => ({ content }))];
    let i = 0;
    const iv = setInterval(() => {
      if (i < parts.length) return res.write(`data: ${JSON.stringify({ choices: [{ delta: parts[i++] }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [], timings: { predicted_n: 40, predicted_per_second: 42.5, prompt_n: 12, prompt_per_second: 310.2 } })}\n\ndata: [DONE]\n\n`);
      clearInterval(iv); res.end();
    }, 250);
  });
}).listen(port, '127.0.0.1');
