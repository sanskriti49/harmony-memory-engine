/** Shows reminders while Harmony's page is closed. It keeps no copies of the site, so a new release is always used. */
const placeOf = ({ user, tasks }) => `#remind/${encodeURIComponent(user || "")}/${(tasks || []).join(",")}`;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("push", (e) => {
  let m = {};
  try { m = e.data.json(); } catch { /* shown as a plain reminder */ }
  e.waitUntil(self.registration.showNotification(m.title || "Reminder", {
    body: m.body || "", tag: m.tag, renotify: !!m.tag, icon: "/assets/icon-192.png", badge: "/assets/badge.png", data: m,
  }));
});

self.addEventListener("notificationclick", (e) => {
  e.notification.close();
  const place = e.notification.data?.tasks?.length ? placeOf(e.notification.data) : "#tasks";
  e.waitUntil((async () => {
    const [page] = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    if (!page) return self.clients.openWindow(`/${place}`);
    page.postMessage({ place });
    return page.focus();
  })());
});
