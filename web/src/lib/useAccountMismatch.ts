import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { accountHint, forgetLinkAccount, linkAccount, rememberLinkAccount } from "./account";
import { useAuth } from "./supabase";

/**
 * True when the page was opened from a Claude link of another Philo account than
 * the one signed in here. Personal features must then stay off (no comments,
 * protocol or handoffs in the wrong account).
 */
export function useAccountMismatch(): { mismatch: boolean; dismiss: () => void } {
  const { session } = useAuth();
  const [params, setParams] = useSearchParams();
  const [mismatch, setMismatch] = useState(false);
  const fromUrl = params.get("a");

  useEffect(() => {
    if (!fromUrl) return;
    rememberLinkAccount(fromUrl);
    const next = new URLSearchParams(params);
    next.delete("a");
    setParams(next, { replace: true, preventScrollReset: true });
  }, [fromUrl, params, setParams]);

  useEffect(() => {
    let live = true;
    const expected = fromUrl || linkAccount();
    if (!session || !expected) { setMismatch(false); return; }
    accountHint(session.user.id).then((mine) => {
      if (!live) return;
      if (mine === expected.toLowerCase()) { forgetLinkAccount(); setMismatch(false); }
      else setMismatch(true);
    });
    return () => { live = false; };
  }, [session, fromUrl]);

  return { mismatch, dismiss: () => { forgetLinkAccount(); setMismatch(false); } };
}
