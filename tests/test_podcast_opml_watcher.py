"""Unit tests for podcast_opml_watcher (no network, no podcast2md)."""

import contextlib
import json
import logging
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

import feedparser
import requests

# The module opens podcast_watcher.log in the current directory on import.
with mock.patch("logging.FileHandler", lambda *_: logging.NullHandler()):
    import podcast_opml_watcher as w

FEED = "https://feed.example/rss"


def setUpModule():
    logging.disable(logging.CRITICAL)
    unittest.addModuleCleanup(logging.disable, logging.NOTSET)


def parse(*items):
    """Parse RSS items the way feedparser does it for a real feed."""
    xml = (
        '<rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/">'
        f"<channel><title>Feed</title>{''.join(items)}</channel></rss>"
    )
    return feedparser.parse(xml)


def item(number, url=None, title=True):
    """An RSS item, published on the given day of January 2026."""
    url = url or f"https://cdn.example/{number}.mp3"
    return (
        f"<item><guid>id-{number}</guid>"
        + (f"<title>Episode {number}</title>" if title else "")
        + f"<link>https://pod.example/{number}</link>"
        f"<pubDate>{number:02} Jan 2026 10:00:00 GMT</pubDate>"
        f'<enclosure url="{url}" type="audio/mpeg" length="1"/></item>'
    )


def entry(xml):
    return parse(xml).entries[0]


class FakeResponse:
    """A requests response whose body is the URL."""

    def __init__(self, url, status=200):
        self.url = url
        self.status_code = 404 if "missing" in url else status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def iter_content(self, chunk_size):
        yield self.url.encode()


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name


class TestParseOpml(TempDirTestCase):
    def test_nested_feeds(self):
        path = Path(self.dir, "feeds.opml")
        path.write_text(
            '<opml version="2.0"><body><outline text="Group">'
            '<outline text="A" title="Title A" xmlUrl="https://a.example/rss"'
            ' htmlUrl="https://a.example" description="About A"/>'
            '<outline text="B" xmlUrl="https://b.example/rss"/>'
            '<outline xmlUrl="https://c.example/rss"/>'
            "</outline></body></opml>"
        )
        feeds = w.parse_opml(path)
        self.assertEqual(
            feeds[0],
            {
                "xml_url": "https://a.example/rss",
                "title": "Title A",
                "html_url": "https://a.example",
                "description": "About A",
            },
        )
        self.assertEqual([f["title"] for f in feeds[1:]], ["B", "Unknown Podcast"])


class TestState(TempDirTestCase):
    EMPTY: ClassVar[dict] = {"feeds": {}, "last_check": None}

    def test_save_and_load(self):
        path = os.path.join(self.dir, "new", "state.json")
        state = {"feeds": {FEED: {"processed_episodes": {}}}, "last_check": "now"}
        w.save_state(state, path)
        self.assertEqual(w.load_state(path), state)

    def test_missing_or_broken_file(self):
        path = Path(self.dir, "state.json")
        self.assertEqual(w.load_state(path), self.EMPTY)
        path.write_text("{")
        self.assertEqual(w.load_state(path), self.EMPTY)


class TestEpisodeFields(unittest.TestCase):
    def test_identifier(self):
        self.assertEqual(w.get_episode_identifier(entry(item(1))), "id-1")

    def test_identifier_without_guid(self):
        def identifier(title, date):
            return w.get_episode_identifier(
                entry(
                    f"<item><title>{title}</title><pubDate>{date}</pubDate>"
                    "<description>x</description></item>"
                )
            )

        first = identifier("A", "01 Jan 2026")
        self.assertEqual(first, identifier("A", "01 Jan 2026"))
        self.assertNotEqual(first, identifier("B", "01 Jan 2026"))
        self.assertNotEqual(first, identifier("A", "02 Jan 2026"))

    def test_sanitize_filename(self):
        self.assertEqual(w.sanitize_filename("a/b: c?.md"), "a_b__c_.md")
        self.assertEqual(w.sanitize_filename("Räksmörgås-1"), "Räksmörgås-1")
        self.assertEqual(len(w.sanitize_filename("x" * 200)), 100)

    def test_audio_url_prefers_audio_enclosure(self):
        both = entry(
            "<item><title>A</title>"
            '<enclosure url="https://x.example/a.jpg" type="image/jpeg"/>'
            '<enclosure url="https://x.example/a.mp3" type="audio/mpeg"/></item>'
        )
        self.assertEqual(w.get_audio_url(both), "https://x.example/a.mp3")

    def test_audio_url_falls_back_to_first_enclosure(self):
        other = entry(
            "<item><title>A</title>"
            '<enclosure url="https://x.example/a" type="application/x"/></item>'
        )
        self.assertEqual(w.get_audio_url(other), "https://x.example/a")

    def test_audio_url_from_media_content(self):
        media = entry(
            "<item><title>A</title>"
            '<media:content url="https://x.example/a.mp3" type="audio/mpeg"/></item>'
        )
        self.assertEqual(w.get_audio_url(media), "https://x.example/a.mp3")

    def test_audio_url_from_media_content_without_type(self):
        media = entry(
            "<item><title>A</title>"
            '<media:content url="https://x.example/a.mp3"/></item>'
        )
        self.assertEqual(w.get_audio_url(media), "https://x.example/a.mp3")

    def test_no_audio_url(self):
        self.assertIsNone(w.get_audio_url(entry("<item><title>A</title></item>")))

    def test_episode_url(self):
        self.assertEqual(w.get_episode_url(entry(item(1))), "https://pod.example/1")
        self.assertIsNone(w.get_episode_url(entry("<item><title>A</title></item>")))

    def test_episode_date(self):
        self.assertEqual(
            w.get_episode_date(entry(item(3))), datetime(2026, 1, 3, 10, tzinfo=UTC)
        )
        before = datetime.now(UTC)
        undated = w.get_episode_date(entry("<item><title>A</title></item>"))
        self.assertGreaterEqual(undated, before)


class TestGetFeedEpisodes(unittest.TestCase):
    def test_entries_and_feed(self):
        with mock.patch.object(w.feedparser, "parse", return_value=parse(item(1))):
            episodes, feed = w.get_feed_episodes(FEED)
        self.assertEqual([e.title for e in episodes], ["Episode 1"])
        self.assertEqual(feed.title, "Feed")

    def test_empty_feed_and_errors(self):
        with mock.patch.object(w.feedparser, "parse", return_value=parse()):
            self.assertEqual(w.get_feed_episodes(FEED)[0], [])
        with mock.patch.object(w.feedparser, "parse", side_effect=OSError):
            self.assertEqual(w.get_feed_episodes(FEED), ([], {}))


class TestDownloadEpisode(TempDirTestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(
            w.requests, "get", side_effect=lambda url, **_: FakeResponse(url)
        )
        self.get = patcher.start()
        self.addCleanup(patcher.stop)

    def test_uses_the_name_in_the_url(self):
        path = w.download_episode(entry(item(1)), self.dir)
        self.assertEqual(path, os.path.join(self.dir, "1.mp3"))
        self.assertEqual(Path(path).read_text(), "https://cdn.example/1.mp3")

    def test_name_from_title_and_content_type(self):
        for content_type, extension in {
            "audio/mpeg": ".mp3",
            "audio/mp4": ".m4a",
            "audio/ogg": ".ogg",
        }.items():
            with self.subTest(content_type=content_type):
                episode = entry(
                    "<item><title>Part 1: Go</title><enclosure"
                    f' url="https://x.example/play" type="{content_type}"/></item>'
                )
                self.assertEqual(
                    w.download_episode(episode, self.dir),
                    os.path.join(self.dir, f"Part_1__Go{extension}"),
                )

    def test_failures_return_none(self):
        self.assertIsNone(
            w.download_episode(entry("<item><title>A</title></item>"), self.dir)
        )
        missing = entry(item(1, "https://cdn.example/missing.mp3"))
        self.assertIsNone(w.download_episode(missing, self.dir))
        self.assertEqual(os.listdir(self.dir), [])

    def test_temporary_errors_are_raised(self):
        for error in (requests.ConnectionError(), requests.Timeout()):
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.get.side_effect = error
                w.download_episode(entry(item(1)), self.dir)
        for status in (429, 500, 503):
            with self.subTest(status=status), self.assertRaises(requests.HTTPError):
                self.get.side_effect = [FakeResponse("busy", status)]
                w.download_episode(entry(item(1)), self.dir)

    def test_other_errors_are_not_raised(self):
        for reply in (
            FakeResponse("denied", 403),
            requests.exceptions.InvalidURL(),
            OSError("disk full"),
        ):
            with self.subTest(reply=reply):
                self.get.side_effect = [reply]
                self.assertIsNone(w.download_episode(entry(item(1)), self.dir))

    def test_downloads_have_a_timeout(self):
        w.download_episode(entry(item(1)), self.dir)
        self.assertGreater(self.get.call_args.kwargs["timeout"], 0)


class TestTranscribeEpisode(TempDirTestCase):
    def transcribe(self, config=None, returncode=0, episode_url=None):
        self.out = os.path.join(self.dir, "Podcast")
        result = SimpleNamespace(returncode=returncode, stderr="error")
        with mock.patch.object(w.subprocess, "run", return_value=result) as run:
            path = w.transcribe_episode(
                "/tmp/a.mp3",
                self.out,
                "Podcast",
                "Part 1: Go",
                datetime.now(UTC),
                {**w.DEFAULT_CONFIG, **(config or {})},
                episode_url,
            )
        return path, run.call_args.args[0]

    def test_default_command(self):
        path, command = self.transcribe()
        self.assertEqual(path, os.path.join(self.out, "Part_1__Go.md"))
        self.assertEqual(
            command,
            ["podcast2md", "/tmp/a.mp3", "--model", "base", "--output", path]
            + ["--format", "--links", "--refs"],
        )
        self.assertTrue(os.path.isdir(os.path.join(self.out, "images")))

    def test_options(self):
        config = {
            "podcast2md_path": "/opt/p2m",
            "podcast2md_model": "tiny",
            "apply_formatting": False,
            "create_links": False,
            "create_refs": False,
            "vault_path": "/vault",
        }
        path, command = self.transcribe(config, episode_url="https://pod.example/1")
        self.assertEqual(
            command,
            ["/opt/p2m", "/tmp/a.mp3", "--model", "tiny", "--output", path]
            + ["--vault", "/vault", "--episode-url", "https://pod.example/1"],
        )

    def test_failure_returns_none(self):
        self.assertIsNone(self.transcribe(returncode=1)[0])


class ProcessTestCase(TempDirTestCase):
    """Processes episodes with a fake transcription."""

    def setUp(self):
        super().setUp()
        self.config = {**w.DEFAULT_CONFIG, "output_root": self.dir}
        self.state = {"feeds": {}, "last_check": None}
        self.feed = {"xml_url": FEED, "title": "My Podcast"}
        self.transcribed = []

        def transcribe(audio, output_dir, podcast, title, *_):
            self.transcribed.append(title)
            return os.path.join(output_dir, "x.md")

        self.patch(w, "transcribe_episode", transcribe)
        self.sleep = self.patch(w.time, "sleep", mock.Mock())

    def patch(self, target, name, new):
        patcher = mock.patch.object(target, name, new)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def processed(self):
        return self.state["feeds"][FEED]["processed_episodes"]


class TestProcessEpisode(ProcessTestCase):
    def process(self, episode):
        return w.process_episode(
            self.feed, episode, self.config, self.dir, self.state
        )

    def test_success_is_saved_and_not_repeated(self):
        self.patch(w, "download_episode", lambda *_: "a.mp3")
        self.assertTrue(self.process(entry(item(1))))
        saved = self.processed()["id-1"]
        self.assertEqual(saved["title"], "Episode 1")
        self.assertEqual(saved["date"], "2026-01-01T10:00:00+00:00")
        self.assertEqual(saved["episode_url"], "https://pod.example/1")
        self.assertEqual(
            saved["output_file"], os.path.join(self.dir, "My_Podcast", "x.md")
        )
        self.assertFalse(self.process(entry(item(1))))
        self.assertEqual(self.transcribed, ["Episode 1"])
        json.dumps(self.state)

    def test_failures_are_not_marked_as_processed(self):
        self.patch(w, "download_episode", lambda *_: None)
        self.assertFalse(self.process(entry(item(1))))
        self.patch(w, "download_episode", lambda *_: "a.mp3")
        self.patch(w, "transcribe_episode", lambda *_: None)
        self.assertFalse(self.process(entry(item(1))))
        self.assertEqual(self.state["feeds"], {})

    def test_unexpected_errors_are_retried(self):
        self.patch(
            w, "download_episode", mock.Mock(side_effect=[OSError, OSError, "a.mp3"])
        )
        self.assertTrue(self.process(entry(item(1))))
        self.assertEqual(self.sleep.call_args_list, [mock.call(300)] * 2)

    def test_failed_downloads_are_retried(self):
        replies = [requests.ConnectionError(), FakeResponse("audio")]
        self.patch(w.requests, "get", mock.Mock(side_effect=replies))
        self.assertTrue(self.process(entry(item(1))))
        self.assertEqual(self.sleep.call_count, 1)

    def test_retries_end(self):
        get = self.patch(
            w.requests, "get", mock.Mock(side_effect=requests.ConnectionError)
        )
        self.assertFalse(self.process(entry(item(1))))
        self.assertEqual(get.call_count, 3)
        self.assertEqual(self.state["feeds"], {})

    def test_missing_files_are_not_retried(self):
        get = self.patch(
            w.requests, "get", mock.Mock(return_value=FakeResponse("missing"))
        )
        self.assertFalse(self.process(entry(item(1))))
        self.assertEqual(get.call_count, 1)

    def test_same_file_name_in_two_episodes(self):
        """Episode 2 is downloaded while episode 1 is being transcribed."""
        first, second = (
            entry(item(n, f"https://cdn.example/{n}/audio.mp3")) for n in (1, 2)
        )
        audio = {}

        def transcribe(path, _dir, _podcast, title, *_):
            if title == "Episode 1":
                self.process(second)
            audio[title] = Path(path).read_text()
            return "x.md"

        self.patch(w, "transcribe_episode", transcribe)
        self.patch(w.requests, "get", lambda url, **_: FakeResponse(url))
        self.assertTrue(self.process(first))
        self.assertEqual(audio["Episode 1"], "https://cdn.example/1/audio.mp3")
        self.assertEqual(audio["Episode 2"], "https://cdn.example/2/audio.mp3")
        self.assertEqual(os.listdir(self.dir), [])  # temporary files are removed

    def test_processed_episode_without_title(self):
        self.patch(w, "download_episode", lambda *_: "a.mp3")
        episode = entry(item(1, title=False))
        self.assertTrue(self.process(episode))
        self.assertFalse(self.process(episode))
        self.assertEqual(self.transcribed, ["Unknown Episode"])


class TestProcessFeed(ProcessTestCase):
    def setUp(self):
        super().setUp()
        self.config["max_concurrent_downloads"] = 1  # keeps the order
        self.patch(w, "download_episode", lambda *_: "a.mp3")
        self.items = [item(2), item(3), item(1)]
        self.patch(
            w,
            "get_feed_episodes",
            lambda _: (parse(*self.items).entries, parse().feed),
        )

    def process(self, limit=None):
        return w.process_feed(self.feed, self.state, self.config, limit)

    def test_newest_first_and_only_new_episodes(self):
        self.assertEqual(self.process(), 3)
        self.assertEqual(self.transcribed, ["Episode 3", "Episode 2", "Episode 1"])
        self.assertEqual(self.feed["title"], "Feed")
        self.items.append(item(4))
        self.assertEqual(self.process(), 1)
        self.assertEqual(self.transcribed[-1], "Episode 4")

    def test_initial_limit(self):
        for limit, count in {"2": 2, "all": 3, "x": 3}.items():
            with self.subTest(limit=limit):
                self.state["feeds"].clear()
                self.assertEqual(self.process(limit), count)

    def test_one_failure_does_not_stop_the_others(self):
        def download(episode, _):
            return None if episode.title == "Episode 2" else "a.mp3"

        self.patch(w, "download_episode", download)
        self.assertEqual(self.process(), 2)
        self.assertEqual(sorted(self.processed()), ["id-1", "id-3"])

    def test_initial_limit_holds_for_later_checks(self):
        self.assertEqual(self.process("1"), 1)
        self.assertEqual(self.process(), 0)
        self.assertTrue(self.processed()["id-1"]["skipped"])
        self.assertNotIn("skipped", self.processed()["id-3"])
        self.items.append(item(4))
        self.assertEqual(self.process(), 1)
        self.assertEqual(self.transcribed, ["Episode 3", "Episode 4"])

    def test_failure_within_the_initial_limit_is_not_skipped(self):
        self.patch(w, "download_episode", lambda *_: None)
        self.assertEqual(self.process("1"), 0)
        self.patch(w, "download_episode", lambda *_: "a.mp3")
        self.assertEqual(self.process(), 1)
        self.assertEqual(self.transcribed, ["Episode 3"])


class TestMain(TempDirTestCase):
    def run_main(self, *arguments, feeds=1):
        outlines = f'<outline text="A" xmlUrl="{FEED}"/>' * feeds
        Path(self.dir, "f.opml").write_text(f"<opml><body>{outlines}</body></opml>")
        with (
            contextlib.chdir(self.dir),
            mock.patch.object(sys, "argv", ["watcher", "f.opml", *arguments]),
            mock.patch.object(w, "process_feed", return_value=1) as process,
        ):
            w.main()
        return process.call_args.args

    def test_once_with_defaults(self):
        feed, _, config, initial = self.run_main("--once")
        self.assertEqual(feed["xml_url"], FEED)
        self.assertEqual(config, w.DEFAULT_CONFIG)
        self.assertIsNone(initial)
        state = json.loads(Path(self.dir, "podcast_watcher_state.json").read_text())
        self.assertIsNotNone(state["last_check"])

    def test_arguments_override_the_config_file(self):
        Path(self.dir, "c.json").write_text(
            '{"podcast2md_model": "small", "retry_delay": 1, "output_root": "cfg"}'
        )
        _, _, config, initial = self.run_main(
            *("--once", "--config", "c.json", "--model", "tiny", "--initial", "5"),
            *("--output-dir", "out", "--state-file", "s.json", "--skip-links"),
        )
        self.assertEqual(initial, "5")
        self.assertEqual(config["podcast2md_model"], "tiny")
        self.assertEqual(config["retry_delay"], 1)
        self.assertEqual(config["output_root"], "out")
        self.assertFalse(config["create_links"])
        self.assertTrue(config["create_refs"])
        self.assertTrue(Path(self.dir, "s.json").exists())

    def test_no_feeds_is_an_error(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_main("--once", feeds=0)
        self.assertEqual(caught.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
