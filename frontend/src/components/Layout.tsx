import { Command } from "cmdk";
import { motion } from "framer-motion";
import { Menu, Moon, Search, Sun } from "lucide-react";
import { Dialog } from "radix-ui";
import { Suspense, useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { useHealth } from "@/hooks/queries";
import { cn } from "@/lib/cn";
import { settings, updateSettings } from "@/lib/settings";
import { NAV } from "@/nav";
import { Button } from "./ui/button";
import { Loading } from "./ui/parts";

const toggleTheme = () => updateSettings({ theme: settings.get().theme === "dark" ? "light" : "dark" });

function ServerStatus() {
  const health = useHealth();
  const [dot, text] = health.isPending ? ["bg-muted", "Connecting"] : health.error ? ["bg-danger", "Server offline"]
    : health.data.status === "ok" ? ["bg-accent", "All models ready"] : ["bg-warn", "Some models unavailable"];
  return <p role="status" className="flex items-center gap-2 text-xs text-muted"><span aria-hidden className={cn("size-2 rounded-full", dot)} />{text}</p>;
}

function CommandMenu({ open, setOpen }: { open: boolean; setOpen: (open: boolean) => void }) {
  const navigate = useNavigate();
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setOpen(!open);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, setOpen]);
  const run = (action: () => void) => () => {
    setOpen(false);
    action();
  };
  const item = "flex h-10 cursor-pointer items-center gap-3 rounded-sm px-3 data-[selected=true]:bg-raised [&_svg]:size-4 [&_svg]:text-muted";
  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-bg/80" />
        <Dialog.Content aria-describedby={undefined} className="fixed top-[15vh] left-1/2 z-50 w-[min(520px,calc(100vw-32px))] -translate-x-1/2 overflow-hidden rounded-lg border bg-surface">
          <Dialog.Title className="sr-only">Command menu</Dialog.Title>
          <Command label="Command menu">
            <Command.Input placeholder="Go to a screen or run a command" className="h-12 w-full border-b bg-transparent px-4 text-base outline-none placeholder:text-muted" />
            <Command.List className="max-h-[360px] overflow-y-auto p-2">
              <Command.Empty className="p-4 text-center text-muted">Nothing matches.</Command.Empty>
              {NAV.map(({ to, label, icon: Icon }) => <Command.Item key={to} className={item} onSelect={run(() => void navigate(to))}><Icon aria-hidden />{label}</Command.Item>)}
              <Command.Item className={item} onSelect={run(toggleTheme)}><Sun aria-hidden />Switch theme</Command.Item>
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function Layout() {
  const { pathname } = useLocation();
  const { theme } = settings.use();
  const [menu, setMenu] = useState(false);
  const main = useRef<HTMLElement>(null);
  const first = useRef(true);
  const page = NAV.find((n) => n.to === pathname)?.label;

  useEffect(() => {
    document.title = page ? `${page} · MIRA` : "MIRA";
    window.scrollTo(0, 0);
    // Tell keyboard and screen-reader users that the screen changed, but not on first load.
    if (first.current) first.current = false;
    else main.current?.focus({ preventScroll: true });
  }, [page, pathname]);

  return (
    <div className="min-h-dvh md:grid md:grid-cols-[224px_minmax(0,1fr)]">
      <a href="#main" className="sr-only z-50 rounded-sm bg-accent px-4 py-2 text-on-accent focus:not-sr-only focus:fixed focus:top-2 focus:left-2">Skip to content</a>
      <aside className="sticky top-0 hidden h-dvh flex-col border-r bg-surface p-3 md:flex">
        <div className="flex items-center gap-2 px-3 py-2 text-base font-semibold tracking-tight"><img src="/favicon.svg" alt="" className="size-6" />MIRA</div>
        <button type="button" onClick={() => setMenu(true)} className="my-3 flex h-9 items-center gap-2 rounded-sm border px-3 text-muted hover:text-text">
          <Search aria-hidden className="size-4" />Search<kbd className="ml-auto font-mono text-xs">Ctrl K</kbd>
        </button>
        <nav aria-label="Main" className="flex-1 space-y-1 overflow-y-auto">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end className={({ isActive }) => cn("flex h-9 items-center gap-3 rounded-sm px-3 text-muted transition-colors duration-150 hover:text-text", isActive && "bg-raised font-medium text-text")}><Icon aria-hidden className="size-4" />{label}</NavLink>
          ))}
        </nav>
        <div className="flex items-center justify-between px-3 pt-3">
          <ServerStatus />
          <button type="button" onClick={toggleTheme} aria-label={`Use ${theme === "dark" ? "light" : "dark"} theme`} className="grid size-8 place-items-center rounded-sm text-muted hover:text-text">{theme === "dark" ? <Sun aria-hidden className="size-4" /> : <Moon aria-hidden className="size-4" />}</button>
        </div>
      </aside>
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b bg-surface px-4 md:hidden">
        <span className="flex items-center gap-2 text-base font-semibold"><img src="/favicon.svg" alt="" className="size-6" />MIRA</span>
        <ServerStatus />
        <Button size="icon" variant="ghost" aria-label="All screens" onClick={() => setMenu(true)}><Menu aria-hidden /></Button>
      </header>
      <main id="main" ref={main} tabIndex={-1} className="mx-auto w-full max-w-[1120px] min-w-0 px-4 pt-6 pb-24 outline-none md:px-8 md:py-8">
        <motion.div key={pathname} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.18 }}>
          <Suspense fallback={<Loading className="h-72" />}><Outlet /></Suspense>
        </motion.div>
      </main>
      <nav aria-label="Main, mobile" className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t bg-surface pb-[env(safe-area-inset-bottom)] md:hidden">
        {NAV.slice(0, 5).map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end className={({ isActive }) => cn("flex h-14 flex-col items-center justify-center gap-1 text-xs text-muted", isActive && "text-accent")}><Icon aria-hidden className="size-5" />{label.split(" ")[0]}</NavLink>
        ))}
      </nav>
      <CommandMenu open={menu} setOpen={setMenu} />
    </div>
  );
}
