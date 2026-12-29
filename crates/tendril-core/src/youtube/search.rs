use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use rustypipe::client::RustyPipe;
use rustypipe::error::{Error as RustyPipeError, ExtractionError};
use rustypipe::model::TrackItem;

/// A single YouTube Music search result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub video_id: String,
    pub title: String,
    pub channel: String,
    pub duration_secs: u32,
    pub thumbnail_url: String,
}

impl SearchResult {
    /// Title a queued job gets: `"{channel} - {title}"`, or just the title
    /// when there's no channel. The output folder is named from this, so the
    /// "already processed" check must use it too, not the bare title.
    pub fn job_title(&self) -> String {
        if self.channel.is_empty() {
            self.title.clone()
        } else {
            format!("{} - {}", self.channel, self.title)
        }
    }
}

/// Build the YouTube client, keeping its cache file and error reports in
/// `storage_dir`.
///
/// Without an explicit storage dir, rustypipe writes `rustypipe_cache.json`
/// and `rustypipe_reports/` into the current working directory, which is `/`
/// for a Finder-launched `.app` (not writable) and wherever the exe was
/// started from on Windows. Build this once and reuse it so the cached
/// client versions and visitor data carry across searches.
pub fn client(storage_dir: &Path) -> Result<RustyPipe, crate::error::YoutubeError> {
    RustyPipe::builder()
        .storage_dir(storage_dir)
        .build()
        .map_err(|e| crate::error::YoutubeError::Search(format!("failed to create client: {e}")))
}

/// Search YouTube Music for songs and music videos matching `query`.
///
/// Queries tracks and videos separately (each tab includes duration data
/// that the combined endpoint omits) and interleaves the results,
/// deduplicating by video ID.
///
/// A YouTube link instead returns just the video it points to. Searching for
/// the link as text often finds unrelated videos.
pub async fn search(
    rp: &RustyPipe,
    query: &str,
) -> Result<Vec<SearchResult>, crate::error::YoutubeError> {
    match parse_link(query) {
        Some(Link::Video(id)) => return Ok(vec![lookup(rp, &id).await?]),
        Some(Link::Other) => {
            return Err(crate::error::YoutubeError::Link(
                "that YouTube link isn't for a single video".into(),
            ));
        }
        None => {}
    }

    let q = rp.query();

    let (tracks, videos) =
        tokio::join!(q.music_search_tracks(query), q.music_search_videos(query),);

    let mut seen = HashSet::new();

    let track_items = match tracks {
        Ok(r) => r.items.items,
        Err(e) => {
            if videos.is_err() {
                return Err(crate::error::YoutubeError::Search(format!(
                    "search failed for both tabs: tracks={e}, videos={:?}",
                    videos.as_ref().err().map(|e| e.to_string())
                )));
            }
            tracing::warn!("music_search_tracks failed (continuing with video results only): {e}");
            Vec::new()
        }
    };
    let video_items = match videos {
        Ok(r) => r.items.items,
        Err(e) => {
            // tracks was Ok if we got here (the both-fail case is handled above).
            tracing::warn!("music_search_videos failed (continuing with track results only): {e}");
            Vec::new()
        }
    };

    // Interleave: video, song, video, song, ...
    let mut items = Vec::new();
    let mut ti = track_items.into_iter();
    let mut vi = video_items.into_iter();
    loop {
        let v = vi.next();
        let t = ti.next();
        if v.is_none() && t.is_none() {
            break;
        }
        for item in [v, t].into_iter().flatten() {
            if seen.insert(item.id.clone()) {
                items.push(map_track_item(item));
            }
        }
    }

    Ok(items)
}

/// Look up one video. YouTube Music's details give the same title and artist
/// as its search does, so the output folder name matches either way.
async fn lookup(
    rp: &RustyPipe,
    video_id: &str,
) -> Result<SearchResult, crate::error::YoutubeError> {
    match rp.query().music_details(video_id).await {
        Ok(details) => Ok(map_track_item(details.track)),
        Err(RustyPipeError::Extraction(ExtractionError::NotFound { .. })) => Err(
            crate::error::YoutubeError::Link("no video found at that YouTube link".into()),
        ),
        Err(e) => Err(crate::error::YoutubeError::Link(format!(
            "couldn't look up that YouTube link: {e}"
        ))),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Link {
    /// A link to one video, which may also name a playlist or a start time.
    Video(String),
    /// A YouTube link with no usable video ID, such as a playlist or channel.
    Other,
}

/// Recognize a YouTube link, with or without `https://`. `None` means the
/// text is an ordinary search.
fn parse_link(text: &str) -> Option<Link> {
    let text = text.trim();
    if text.contains(char::is_whitespace) {
        return None;
    }
    let url = if text.contains("://") {
        reqwest::Url::parse(text)
    } else {
        reqwest::Url::parse(&format!("https://{text}"))
    }
    .ok()?;

    let mut path = url.path_segments()?;
    let id = match url.host_str()? {
        "youtu.be" | "www.youtu.be" => path.next().map(str::to_owned),
        "youtube.com"
        | "www.youtube.com"
        | "m.youtube.com"
        | "music.youtube.com"
        | "www.youtube-nocookie.com" => match path.next() {
            Some("shorts" | "live" | "embed" | "v") => path.next().map(str::to_owned),
            Some("watch") => url
                .query_pairs()
                .find(|(key, _)| key == "v")
                .map(|(_, id)| id.into_owned()),
            _ => None,
        },
        _ => return None,
    };
    let is_id = |id: &String| {
        id.len() == 11
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    };
    Some(id.filter(is_id).map_or(Link::Other, Link::Video))
}

fn map_track_item(t: TrackItem) -> SearchResult {
    let channel = t
        .artists
        .iter()
        .map(|a| a.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    SearchResult {
        thumbnail_url: t
            .cover
            .first()
            .map(|c| c.url.clone())
            .unwrap_or_else(|| format!("https://i.ytimg.com/vi/{}/hqdefault.jpg", t.id)),
        video_id: t.id,
        title: t.name,
        channel,
        duration_secs: t.duration.unwrap_or(0),
    }
}

/// Get autocomplete suggestions for a partial query.
pub async fn autocomplete(
    rp: &RustyPipe,
    partial: &str,
) -> Result<Vec<String>, crate::error::YoutubeError> {
    rp.query()
        .search_suggestion(partial)
        .await
        .map_err(|e| crate::error::YoutubeError::Search(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_links_give_the_video_id() {
        for link in [
            "https://www.youtube.com/watch?v=9bZkp7q19f0",
            "  https://www.youtube.com/watch?v=9bZkp7q19f0\n",
            "https://www.youtube.com/watch?list=PL123&v=9bZkp7q19f0&t=10s",
            "http://m.youtube.com/watch?v=9bZkp7q19f0",
            "https://music.youtube.com/watch?v=9bZkp7q19f0&si=abc",
            "https://youtu.be/9bZkp7q19f0?si=abc",
            "https://WWW.YouTube.com/shorts/9bZkp7q19f0",
            "https://www.youtube.com/live/9bZkp7q19f0",
            "https://www.youtube.com/embed/9bZkp7q19f0",
            "youtube.com/watch?v=9bZkp7q19f0",
            "youtu.be/9bZkp7q19f0",
        ] {
            let expected = Some(Link::Video("9bZkp7q19f0".into()));
            assert_eq!(parse_link(link), expected, "{link}");
        }
    }

    #[test]
    fn other_youtube_links_are_not_searched_for() {
        for link in [
            "https://www.youtube.com/playlist?list=PL123",
            "https://www.youtube.com/@officialpsy",
            "https://www.youtube.com/watch?v=short",
            "https://youtu.be/",
        ] {
            assert_eq!(parse_link(link), Some(Link::Other), "{link}");
        }
    }

    #[test]
    fn ordinary_searches_are_left_alone() {
        for query in [
            "",
            "gangnam style",
            "9bZkp7q19f0",
            "AC/DC",
            "will.i.am",
            "youtube.com theme song",
            "https://example.com/watch?v=9bZkp7q19f0",
            "https://notyoutube.com/watch?v=9bZkp7q19f0",
        ] {
            assert_eq!(parse_link(query), None, "{query}");
        }
    }
}
