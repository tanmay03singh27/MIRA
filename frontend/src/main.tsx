import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MotionConfig } from "framer-motion";
import { StrictMode, useLayoutEffect } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, isRouteErrorResponse, Link, RouterProvider, useRouteError } from "react-router";
import { Layout } from "@/components/Layout";
import { Button } from "@/components/ui/button";
import { Empty, ErrorState } from "@/components/ui/parts";
import { applyTheme, settings } from "@/lib/settings";
import { Overview } from "@/pages/Overview";
import "./index.css";

const client = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } } });

function Problem() {
  const error = useRouteError();
  if (isRouteErrorResponse(error) && error.status === 404) return <Empty title="This screen does not exist" action={<Button asChild><Link to="/">Go to Overview</Link></Button>} />;
  return <div className="p-6"><ErrorState error={error} onRetry={() => window.location.reload()} /></div>;
}

const router = createBrowserRouter([
  {
    element: <Layout />,
    errorElement: <Problem />,
    children: [
      { index: true, element: <Overview /> },
      { path: "face", lazy: async () => ({ Component: (await import("@/pages/Face")).Face }) },
      { path: "voice", lazy: async () => ({ Component: (await import("@/pages/Voice")).Voice }) },
      { path: "stress", lazy: async () => ({ Component: (await import("@/pages/Stress")).Stress }) },
      { path: "combined", lazy: async () => ({ Component: (await import("@/pages/Combined")).Combined }) },
      { path: "performance", lazy: async () => ({ Component: (await import("@/pages/Performance")).Performance }) },
      { path: "history", lazy: async () => ({ Component: (await import("@/pages/History")).HistoryPage }) },
      { path: "how", lazy: async () => ({ Component: (await import("@/pages/HowItWorks")).HowItWorks }) },
      { path: "about", lazy: async () => ({ Component: (await import("@/pages/About")).About }) },
      { path: "settings", lazy: async () => ({ Component: (await import("@/pages/Settings")).SettingsPage }) },
      { path: "*", element: <Empty title="This screen does not exist" action={<Button asChild><Link to="/">Go to Overview</Link></Button>} /> },
    ],
  },
]);

export function App() {
  const { theme } = settings.use();
  useLayoutEffect(applyTheme, [theme]);
  return <MotionConfig reducedMotion="user"><RouterProvider router={router} /></MotionConfig>;
}

applyTheme();
const root = document.getElementById("root");
if (root) createRoot(root).render(<StrictMode><QueryClientProvider client={client}><App /></QueryClientProvider></StrictMode>);
