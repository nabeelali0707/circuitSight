import { Suspense } from "react";

import Analysis from "@/components/Analysis";

export default function AnalysisPage() {
  return (
    <Suspense>
      <Analysis />
    </Suspense>
  );
}
