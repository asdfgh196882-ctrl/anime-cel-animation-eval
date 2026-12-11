# Final export step for the report docx.
# The report body sits inside the school form's table cells, where Word ignores page breaks.
# So the "참고문헌" heading is pushed to the top of a new page by inserting empty paragraphs
# before it until its page number changes, then the docx is saved and exported to PDF.
param([string]$docx, [string]$pdf, [string]$heading = '참고문헌')

function Find-Heading($doc, $text) {
  $r = $doc.Content
  while ($r.Find.Execute($text)) {
    if ($r.Paragraphs.Item(1).Range.Text.Trim() -eq $text) { return $r }
    $r.Collapse(0)  # continue searching after this match
  }
  return $null
}

$w = New-Object -ComObject Word.Application; $w.Visible = $false
try {
  $doc = $w.Documents.Open($docx)
  $h = Find-Heading $doc $heading
  if ($null -eq $h) { "heading '$heading' not found" }
  else {
    $start = $h.Information(3); $n = 0
    while ($n -lt 60 -and $h.Information(3) -eq $start) {
      $h.Paragraphs.Item(1).Range.InsertParagraphBefore(); $n++
      $doc.Repaginate(); $h = Find-Heading $doc $heading
    }
    "heading '$heading' moved from page $start to page $($h.Information(3)) ($n blank lines)"
  }
  $doc.Save()
  $doc.ExportAsFixedFormat($pdf, 17)
  "pages: " + $doc.ComputeStatistics(2)
  $doc.Close()
} finally { $w.Quit() }
