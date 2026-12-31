import type { ReactNode } from "react";
import { Support } from "@/components/Results";
import { Card, CardTitle, PageHeader } from "@/components/ui/parts";

const Source = ({ href, children }: { href: string; children: ReactNode }) => <a href={href} target="_blank" rel="noreferrer" className="text-accent underline">{children}</a>;

export function About() {
  return (
    <>
      <PageHeader title="About">MIRA (Multimodal Intelligent Risk Assessment) is a student portfolio project about running, combining and explaining small machine learning models honestly.</PageHeader>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardTitle>What it is not</CardTitle>
          <ul className="list-disc space-y-2 pl-5 text-muted">
            <li>It is not a medical or diagnostic tool.</li>
            <li>It must not be used to monitor or judge students, employees or anyone else.</li>
            <li>Expressions and tone do not prove what someone feels. People and cultures express the same feeling in different ways.</li>
          </ul>
        </Card>
        <Card>
          <CardTitle>Known limits</CardTitle>
          <ul className="list-disc space-y-2 pl-5 text-muted">
            <li>The models are often wrong. The voice model does much worse on voices it has not heard, and the face model's accuracy has not been verified.</li>
            <li>The voice model learned from 24 actors performing emotions in North American English.</li>
            <li>The stress model's training data looks computer-generated.</li>
            <li>Fairness across age, gender, skin tone and accent has not been measured.</li>
          </ul>
        </Card>
        <Card>
          <CardTitle>Privacy</CardTitle>
          <ul className="list-disc space-y-2 pl-5 text-muted">
            <li>Photos and recordings are sent to the MIRA server, read once, and discarded. File names are not sent.</li>
            <li>Results are kept only in this browser. You can delete them in History.</li>
            <li>There are no accounts, cookies or trackers.</li>
          </ul>
        </Card>
        <Card>
          <CardTitle>Data and credits</CardTitle>
          <ul className="list-disc space-y-2 pl-5 text-muted">
            <li><Source href="https://zenodo.org/records/1188976">RAVDESS</Source>, Livingstone and Russo, 2018, CC BY-NC-SA 4.0. Used to train the voice model.</li>
            <li>Face training data was not recorded. The labels match FER2013.</li>
            <li><Source href="https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet">YuNet</Source> face detector, Shiqi Yu, MIT licence.</li>
          </ul>
        </Card>
        <div className="lg:col-span-2"><Support /></div>
      </div>
    </>
  );
}
