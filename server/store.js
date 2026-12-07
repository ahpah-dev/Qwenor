// Chat persistence: one JSON file per chat.
import fs from 'node:fs';
import path from 'node:path';
import { DATA } from './engine.js';

const DIR = path.join(DATA, 'chats');
fs.mkdirSync(DIR, { recursive: true });
const file = (id) => {
  if (!/^[\w-]{1,64}$/.test(id)) throw new Error('bad id');
  return path.join(DIR, `${id}.json`);
};

export const listChats = () =>
  fs.readdirSync(DIR).filter((f) => f.endsWith('.json')).map((f) => {
    const { id, title, updatedAt } = JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
    return { id, title, updatedAt };
  }).sort((a, b) => b.updatedAt - a.updatedAt);

export const getChat = (id) => JSON.parse(fs.readFileSync(file(id), 'utf8'));
export const saveChat = (id, chat) => fs.writeFileSync(file(id), JSON.stringify({ ...chat, id, updatedAt: Date.now() }));
export const deleteChat = (id) => fs.rmSync(file(id), { force: true });
