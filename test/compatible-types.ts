import type { OpenAI } from 'openai';
import {
  type Completion,
  type TextCompletion,
  collectStream,
  collectTextStream,
  streamChunkBuilder,
} from 'litellm-typescript';

declare function expectType<T>(value: T): void;
declare const remoteChunks: OpenAI.Chat.Completions.ChatCompletionChunk[];
declare const remoteText: AsyncIterable<OpenAI.Completions.Completion>;
expectType<Completion>(streamChunkBuilder(remoteChunks));
expectType<Completion>(await collectStream(remoteChunks));
expectType<TextCompletion>(await collectTextStream(remoteText));
