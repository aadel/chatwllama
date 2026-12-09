import type { CreateEmbeddingResponse } from "@wllama/wllama";

import { describe, expect, test, vi } from "vite-plus/test";

import { WllamaEmbeddings, type WllamaEmbeddingsInput } from "../src/embeddings.ts";

vi.mock("@wllama/wllama", () => ({
  Wllama: class {
    createEmbedding = vi.fn();
    loadModelFromHF = vi.fn();
  },
}));

const HF_MODEL = { repo: "test/repo", file: "model.Q4_0.gguf" };

const createWllamaEmbeddings = (fields?: Partial<WllamaEmbeddingsInput>) =>
  new WllamaEmbeddings(HF_MODEL, fields as WllamaEmbeddingsInput);

const createMockEmbeddingResponse = (embedding: number[]): CreateEmbeddingResponse =>
  ({
    object: "list",
    data: [
      {
        object: "embedding",
        index: 0,
        embedding: embedding,
      },
    ],
    model: "test-model",
    usage: { prompt_tokens: 4, total_tokens: 4 },
  }) as CreateEmbeddingResponse;

describe("WllamaEmbeddings", () => {
  describe("metadata", () => {
    test("exposes the expected class name", () => {
      expect(WllamaEmbeddings.lc_name()).toBe("WllamaEmbeddings");
    });
  });

  describe("constructor", () => {
    test("uses the default wllama config path", () => {
      expect(createWllamaEmbeddings().wllamaConfigPaths).toEqual({
        default: "../esm/wasm/wllama.wasm",
      });
    });

    test("uses custom wllama config paths when provided", () => {
      expect(
        createWllamaEmbeddings({ wllamaConfigPaths: { default: "/custom/wllama.wasm" } })
          .wllamaConfigPaths,
      ).toEqual({ default: "/custom/wllama.wasm" });
    });

    test("stores the hugging face model", () => {
      expect(createWllamaEmbeddings().HFModel).toEqual(HF_MODEL);
    });

    test("applies default pooling type", () => {
      expect(createWllamaEmbeddings().pooling_type).toBe("mean");
    });

    test("applies the embeddings flag from the fields", () => {
      expect(createWllamaEmbeddings({ embeddings: true }).embeddings).toBe(true);
    });
  });

  describe("initialize", () => {
    test("loads the model with embeddings enabled", async () => {
      const wllamaEmbeddings = createWllamaEmbeddings({ embeddings: true });
      const loadModelFromHF = vi.fn().mockResolvedValue(undefined);
      (wllamaEmbeddings as unknown as { _wllama: unknown })._wllama = {
        loadModelFromHF,
      };

      await wllamaEmbeddings.initialize();

      expect(loadModelFromHF).toHaveBeenCalledWith(
        HF_MODEL,
        expect.objectContaining({ embeddings: true }),
      );
    });
  });

  describe("embedQuery", () => {
    test("returns the embedding vector for the query", async () => {
      const wllamaEmbeddings = createWllamaEmbeddings();
      const createEmbedding = vi
        .fn()
        .mockResolvedValue(createMockEmbeddingResponse([0.1, 0.2, 0.3]));
      (wllamaEmbeddings as unknown as { _wllama: unknown })._wllama = {
        createEmbedding,
      };

      await expect(wllamaEmbeddings.embedQuery("hello")).resolves.toEqual([0.1, 0.2, 0.3]);
      expect(createEmbedding).toHaveBeenCalledWith({ input: "hello" });
    });
  });

  describe("embedDocuments", () => {
    test("returns the embedding vector for each document", async () => {
      const wllamaEmbeddings = createWllamaEmbeddings();
      const createEmbedding = vi.fn().mockResolvedValue({
        ...createMockEmbeddingResponse([0.1, 0.2, 0.3]),
        data: [
          { object: "embedding", index: 0, embedding: [0.1, 0.2, 0.3] },
          { object: "embedding", index: 1, embedding: [0.4, 0.5, 0.6] },
        ],
      } as CreateEmbeddingResponse);
      (wllamaEmbeddings as unknown as { _wllama: unknown })._wllama = {
        createEmbedding,
      };

      await expect(wllamaEmbeddings.embedDocuments(["hello", "world"])).resolves.toEqual([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
      ]);
      expect(createEmbedding).toHaveBeenCalledWith({ input: ["hello", "world"] });
    });
  });
});
