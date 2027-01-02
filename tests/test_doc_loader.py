import unittest
from unittest.mock import MagicMock, patch

from app.doc_loader import REQUEST_TIMEOUT_SECONDS, clean_html, load_document


POSTGRESQL_PAGE = """
<html>
  <body>
    <nav>Site navigation</nav>
    <div id="docContent">
      <div class="navheader">Previous / Up / Next</div>
      <div class="sect1">
        <h2>Constraints <a class="id_link">#</a></h2>
        <div class="toc">Table of contents</div>
        <p>Constraints protect <code>table</code> data.</p>
        <table>
          <tr><th>Level</th><th>Behavior</th></tr>
          <tr><td>Read committed</td><td>Uses a snapshot</td></tr>
        </table>
        <ul>
          <li><p>First list item.</p></li>
          <li><p>Second list item.</p></li>
        </ul>
        <pre>SELECT 1;
  SELECT 2;</pre>
      </div>
      <div class="navfooter">Previous / Up / Next</div>
    </div>
  </body>
</html>
"""


class CleanHTMLTests(unittest.TestCase):
    def test_extracts_document_and_removes_postgresql_navigation(self) -> None:
        content = clean_html(POSTGRESQL_PAGE)

        self.assertIn("## Constraints", content)
        self.assertIn("Constraints protect `table` data.", content)
        self.assertIn("Read committed | Uses a snapshot", content)
        self.assertIn("- First list item.", content)
        self.assertIn("- Second list item.", content)
        self.assertNotRegex(content, r"(?m)^-\s*$")
        self.assertIn("SELECT 1;\n  SELECT 2;", content)
        self.assertNotIn("Site navigation", content)
        self.assertNotIn("Previous / Up / Next", content)
        self.assertNotIn("Table of contents", content)
        self.assertNotIn("## Constraints #", content)

    def test_rejects_html_without_document_content_container(self) -> None:
        with self.assertRaisesRegex(ValueError, "no #docContent"):
            clean_html("<html><body><main>Not PostgreSQL docs</main></body></html>")


class LoadDocumentTests(unittest.TestCase):
    @patch("app.doc_loader.urlopen")
    def test_fetches_and_cleans_a_postgresql_19_page(self, urlopen) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.__exit__.return_value = False
        response.read.return_value = POSTGRESQL_PAGE.encode("utf-8")
        response.headers.get_content_charset.return_value = "utf-8"
        urlopen.return_value = response

        url = "https://www.postgresql.org/docs/19/ddl-constraints.html"
        document = load_document(url)

        self.assertEqual(document.source, url)
        self.assertIn("## Constraints", document.content)
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, url)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], REQUEST_TIMEOUT_SECONDS)

    @patch("app.doc_loader.urlopen")
    def test_rejects_urls_outside_postgresql_19(self, urlopen) -> None:
        with self.assertRaisesRegex(ValueError, "Only PostgreSQL 19"):
            load_document("https://example.com/docs/19/page.html")

        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
