//! Latest-version lookups for the floating dependencies. Everything else is
//! pinned, so there's nothing upstream to compare against.

use crate::deps::github_release;

/// Latest demucs version on PyPI.
pub async fn demucs_latest(client: &reqwest::Client) -> Option<String> {
    let resp = client
        .get("https://pypi.org/pypi/demucs/json")
        .timeout(super::API_TIMEOUT)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let json: serde_json::Value = resp.json().await.ok()?;
    json["info"]["version"].as_str().map(String::from)
}

/// Latest yt-dlp release tag on GitHub.
pub async fn ytdlp_latest(client: &reqwest::Client) -> Option<String> {
    let release = github_release::latest_release(client, "yt-dlp", "yt-dlp")
        .await
        .ok()?;
    Some(release.tag_name)
}
