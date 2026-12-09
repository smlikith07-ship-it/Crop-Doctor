import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    fs: {
      allow: ['.', '../app/samples', '../data/disease_measures.json', '../models/labels.json', '../models/history.json']
        .map((path) => fileURLToPath(new URL(path, import.meta.url))),
    },
  },
});
