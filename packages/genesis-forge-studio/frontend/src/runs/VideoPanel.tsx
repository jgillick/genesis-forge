import { useEffect, useState } from "react";
import { api, fromEpochSeconds } from "../shared/api";
import type { Video } from "../shared/api";

/**
 * A video's name and when it was saved. The name is an iteration, step or episode, depending on
 * how the run triggers its videos.
 */
const videoLabel = (video: Video) => `${video.name} · ${fromEpochSeconds(video.mtime).toLocaleTimeString()}`;

interface VideoPanelProps {
  runId: string;
  /** The newest video saved while the page is open. A new one makes the panel load the list again. */
  latest: Video | null;
}

/** Plays the newest video, or an earlier one picked from the list. */
export function VideoPanel({ runId, latest }: VideoPanelProps) {
  const [videos, setVideos] = useState<Video[]>([]);
  // The name of the video the user picked. Null shows the newest one, and changes as new ones arrive.
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    api.videos(runId).then(
      (list) => {
        if (current) setVideos(list);
      },
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [runId, latest?.name]);

  const video = videos.find(({ name }) => name === picked) ?? videos[0] ?? latest;

  return (
    <div className="panel video-panel">
      <div className="panel-title">
        <h3>{picked ? "Video" : "Latest video"}</h3>
        {videos.length > 1 ? (
          <select
            className="input video-picker"
            aria-label="Video"
            value={picked ?? ""}
            onChange={(event) => setPicked(event.target.value || null)}
          >
            <option value="">Latest · {videoLabel(videos[0])}</option>
            {videos.slice(1).map((earlier) => (
              <option key={earlier.name} value={earlier.name}>
                {videoLabel(earlier)}
              </option>
            ))}
          </select>
        ) : (
          video && <span className="muted">{videoLabel(video)}</span>
        )}
      </div>
      {video ? (
        // The key makes a new player for each video. Otherwise it would keep playing the old one.
        <video key={video.name} src={api.videoUrl(runId, video.name)} controls autoPlay muted loop playsInline />
      ) : (
        <div className="video-empty">No video yet. One is saved as training reaches each recording.</div>
      )}
    </div>
  );
}
