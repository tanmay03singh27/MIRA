import { Activity, AudioLines, BookOpen, ChartNoAxesColumn, ClipboardList, Combine, History, Info, ScanFace, Settings } from "lucide-react";

/** One list drives the sidebar, the mobile bar and the command menu. The first five fit the mobile bar. */
export const NAV = [
  { to: "/", label: "Overview", icon: Activity },
  { to: "/face", label: "Face", icon: ScanFace },
  { to: "/voice", label: "Voice", icon: AudioLines },
  { to: "/stress", label: "Stress check", icon: ClipboardList },
  { to: "/combined", label: "Combined", icon: Combine },
  { to: "/performance", label: "Model performance", icon: ChartNoAxesColumn },
  { to: "/history", label: "History", icon: History },
  { to: "/how", label: "How it works", icon: BookOpen },
  { to: "/about", label: "About", icon: Info },
  { to: "/settings", label: "Settings", icon: Settings },
] as const;
