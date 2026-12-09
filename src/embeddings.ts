import type { HuggingFaceParams } from "@wllama/wllama";

import { Embeddings, type EmbeddingsParams } from "@langchain/core/embeddings";
import { Wllama, type Embedding, type LoadModelParams, type DownloadOptions } from "@wllama/wllama";
import { Logger, LogLevel } from "tslog";

import { type WllamaConfigPaths, CONFIG_PATHS } from "./config-paths";

const DEFAULT_POOLING_TYPE: LoadModelParams["pooling_type"] = "mean";

export interface WllamaEmbeddingsInput extends EmbeddingsParams {
  /**
   * The Wllama configuration paths used to locate the WASM runtime.
   */
  wllamaConfigPaths?: WllamaConfigPaths;
  /**
   * Whether or not the model should be loaded with embeddings support.
   * @default false
   */
  embeddings?: boolean;
  /**
   * The pooling strategy used when computing the embedding of a text.
   * @default "mean"
   */
  pooling_type?: LoadModelParams["pooling_type"];
}

/**
 * Embeds text using the Wllama (llama.cpp WASM) embeddings model.
 */
export class WllamaEmbeddings extends Embeddings {
  static logger: Logger<object>;

  private _wllama: Wllama;

  protected inputs?: WllamaEmbeddingsInput;

  get wllama(): Wllama {
    return this._wllama;
  }
  protected set wllama(value: Wllama) {
    this._wllama = value;
  }

  wllamaConfigPaths: WllamaConfigPaths;

  embeddings?: boolean;

  pooling_type?: LoadModelParams["pooling_type"];

  HFModel: HuggingFaceParams;

  static lc_name() {
    return "WllamaEmbeddings";
  }

  _embeddingType() {
    return "wllama";
  }

  static {
    // Initialize the logger configuration
    WllamaEmbeddings.logger = new Logger({
      minLevel: LogLevel.DEBUG, // Set minimum severity threshold
      name: "WllamaEmbeddings",
    });
  }

  constructor(model: HuggingFaceParams, fields?: WllamaEmbeddingsInput) {
    super({} as EmbeddingsParams);
    this.wllamaConfigPaths = fields?.wllamaConfigPaths ?? CONFIG_PATHS;
    this.inputs = fields;
    this.HFModel = model;
    this.embeddings = fields?.embeddings ?? false;
    this.pooling_type = fields?.pooling_type ?? DEFAULT_POOLING_TYPE;

    this._wllama = new Wllama(this.wllamaConfigPaths);
  }

  async initialize(params?: LoadModelParams & DownloadOptions & { useCache?: boolean }) {
    await this._wllama.loadModelFromHF(this.HFModel, {
      ...params,
      embeddings: this.embeddings,
      pooling_type: this.pooling_type,
    });
  }

  override async embedDocuments(documents: string[]): Promise<number[][]> {
    const response = await this.wllama.createEmbedding({
      input: documents,
    });

    const embeddings = response.data ?? [];

    return embeddings.map((item) => this._parseEmbedding(item.embedding));
  }

  override async embedQuery(document: string): Promise<number[]> {
    const response = await this.wllama.createEmbedding({
      input: document,
    });

    const [embedding] = response.data ?? [];

    return this._parseEmbedding(embedding?.embedding);
  }

  private _parseEmbedding(embedding: Embedding["embedding"] | undefined): number[] {
    if (!embedding) {
      throw new Error("Failed to compute the embedding: no embedding was returned.");
    }

    if (Array.isArray(embedding)) {
      return embedding;
    }

    // The embedding can be returned as a base64 encoded string of float values.
    const binary = atob(embedding);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    const floats = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);

    WllamaEmbeddings.logger.debug("base64 encoded embedding returned");
    
    return Array.from(floats);
  }
}
