import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

export const useHealth = () => useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 15_000 });
export const useModels = () => useQuery({ queryKey: ["models"], queryFn: api.models, staleTime: 60_000 });
