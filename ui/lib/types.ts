export type CollectionStat = { name: string; count: number };
export type UsageByModel = {
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  call_count: number;
};
export type UsageTimeseriesPoint = {
  day: string;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
};

export type AdminStats = {
  rag_chunks_total: number;
  rag_chunks_embedded: number;
  rag_chunks_deprecated: number;
  rag_chunks_by_partition: CollectionStat[];
  vector_chunks_total: number;
  vector_chunks_by_collection: CollectionStat[];
  rag_usage_total_calls: number;
  rag_usage_total_tokens: number;
  rag_usage_by_model: UsageByModel[];
  rag_usage_timeseries: UsageTimeseriesPoint[];
};

