# Builds presentation/coincounter_presentation.pptx from the MCI template via PowerPoint COM.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File presentation\build_deck.ps1
# Figures come from:          python -m presentation.make_figures
# (ASCII only on purpose: Windows PowerShell 5.1 reads scripts without BOM as ANSI.)

param([string]$OutFile)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Fig = Join-Path $PSScriptRoot "figures"
$Out = if ($OutFile) { $OutFile } else { Join-Path $PSScriptRoot "coincounter_presentation.pptx" }
$Template = Get-ChildItem $Root -Filter "Vorlage*_EN.pptx" | Select-Object -First 1
if (-not $Template) { throw "MCI template (Vorlage*_EN.pptx) not found in $Root" }

$EUR = [char]0x20AC; $DOT = [char]0x00B7; $DASH = [char]0x2013; $ARR = [char]0x2192; $DEG = [char]0x00B0; $GE = [char]0x2265
function Rgb($r, $g, $b) { return $r + 256 * $g + 65536 * $b }
$BLUE = Rgb 0 73 131; $ORANGE = Rgb 244 155 0; $LIGHT = Rgb 230 237 244; $GREY = Rgb 90 90 90; $WHITE = Rgb 255 255 255
$FOOTER = "Student presentation - no official MCI presentation"

# layout numbers in the template
$L_TITLE = 1; $L_SECTION = 5; $L_2COL = 6; $L_BUL_PIC = 8; $L_TXT_PIC = 9; $L_TEXT = 10; $L_BULLETS = 11; $L_PIC = 12; $L_CLOSE = 14

$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($Template.FullName, $false, $false, $true)   # with window: charts need it
$layouts = $pres.SlideMaster.CustomLayouts

function New-Slide($layout, $notes) {
    $s = $pres.Slides.AddSlide($pres.Slides.Count + 1, $layouts.Item($layout))
    foreach ($sh in @($s.Shapes)) {
        if ($sh.Name -like "Footer*") { $sh.TextFrame.TextRange.Text = $FOOTER }
    }
    if ($notes) { $s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = $notes }
    return $s
}
function Shape($s, $i) { return $s.Shapes.Item($i) }
function Set-Text($shape, $lines, $size = 0) {
    # lines starting with "- " become second-level bullets
    $txt = ($lines | ForEach-Object { $_ -replace '^- ', '' }) -join "`r"
    $tr = $shape.TextFrame.TextRange
    $tr.Text = $txt
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -like "- *") { $tr.Paragraphs($i + 1).IndentLevel = 2 }
    }
    if ($size -gt 0) { $tr.Font.Size = $size }
}
function Bold-Prefix($shape, $para, $n) {
    $shape.TextFrame.TextRange.Paragraphs($para).Characters(1, $n).Font.Bold = -1
}
function Remove-Shape($s, $namePattern) {
    foreach ($sh in @($s.Shapes)) { if ($sh.Name -like $namePattern) { $sh.Delete() } }
}
function Add-Pic($s, $file, $l, $t, $w, $h) {
    $p = $s.Shapes.AddPicture((Join-Path $Fig $file), 0, -1, $l, $t)
    $p.LockAspectRatio = -1
    $r = [Math]::Min($w / $p.Width, $h / $p.Height)
    $p.Width = $p.Width * $r
    $p.Left = $l + ($w - $p.Width) / 2; $p.Top = $t + ($h - $p.Height) / 2
    $p.AlternativeText = $file
    return $p
}
function Add-Box($s, $text, $l, $t, $w, $h, $fill, $color = $WHITE, $size = 12, $bold = $true, $shapeType = 5) {
    $b = $s.Shapes.AddShape($shapeType, $l, $t, $w, $h)
    $b.Line.Visible = 0
    $b.Fill.ForeColor.RGB = $fill
    $tf = $b.TextFrame; $tf.MarginLeft = 4; $tf.MarginRight = 4; $tf.WordWrap = -1
    $tr = $tf.TextRange; $tr.Text = $text; $tr.Font.Size = $size; $tr.Font.Color.RGB = $color
    $tr.Font.Bold = $(if ($bold) { -1 } else { 0 }); $tr.ParagraphFormat.Alignment = 2
    return $b
}
function Add-Label($s, $text, $l, $t, $w, $h, $size = 12, $color = $GREY, $bold = $false, $align = 1) {
    $b = $s.Shapes.AddTextbox(1, $l, $t, $w, $h)
    $tf = $b.TextFrame; $tf.WordWrap = -1; $tf.MarginLeft = 0; $tf.MarginRight = 0
    $tr = $tf.TextRange; $tr.Text = $text; $tr.Font.Size = $size; $tr.Font.Color.RGB = $color
    $tr.Font.Bold = $(if ($bold) { -1 } else { 0 }); $tr.ParagraphFormat.Alignment = $align
    return $b
}
function Add-Arrow($s, $l, $t, $w, $h) {
    $a = $s.Shapes.AddShape(33, $l, $t, $w, $h)   # msoShapeRightArrow
    $a.Line.Visible = 0; $a.Fill.ForeColor.RGB = $ORANGE
}
function Add-Table($s, $rows, $l, $t, $w, $h, $size = 11, $colW = $null) {
    $nr = $rows.Count; $nc = $rows[0].Count
    $tbl = $s.Shapes.AddTable($nr, $nc, $l, $t, $w, $h)
    $T = $tbl.Table
    if ($colW) { for ($c = 1; $c -le $nc; $c++) { $T.Columns($c).Width = $colW[$c - 1] } }
    for ($r = 1; $r -le $nr; $r++) {
        for ($c = 1; $c -le $nc; $c++) {
            $cell = $T.Cell($r, $c).Shape
            $tr = $cell.TextFrame.TextRange
            $tr.Text = [string]$rows[$r - 1][$c - 1]
            $tr.Font.Size = $size
            $cell.TextFrame.MarginTop = 2; $cell.TextFrame.MarginBottom = 2
            if ($c -gt 1) { $tr.ParagraphFormat.Alignment = 2 }
            if ($r -eq 1) { $tr.Font.Bold = -1; $cell.Fill.ForeColor.RGB = $BLUE; $tr.Font.Color.RGB = $WHITE }
            else { $cell.Fill.ForeColor.RGB = $(if ($r % 2 -eq 0) { $LIGHT } else { $WHITE }); $tr.Font.Color.RGB = Rgb 30 30 30 }
        }
        $T.Rows($r).Height = 10
    }
    return $T
}
function Highlight($T, $r, $c) {
    $T.Cell($r, $c).Shape.Fill.ForeColor.RGB = $ORANGE
    $T.Cell($r, $c).Shape.TextFrame.TextRange.Font.Bold = -1
}

# ---------------------------------------------------------------- 1 title
$s = New-Slide $L_TITLE @"
Simen: Welcome. Our project: take a photo of Euro coins and compute their total value.
We tried three different pipelines and compared them on a test set we photographed and labelled ourselves.
Part 1: deep learning (YOLO + CNN), Part 2: the classical approach, Part 3: our tools and the results.
"@
Set-Text (Shape $s 1) @("CoinCounter")
Set-Text (Shape $s 2) @("Counting Euro coins in a photo", "Image Processing $DOT WS 2026", "Simen Cherubin $DOT Thomas Kleemayr $DOT Simon Franz")

# ---------------------------------------------------------------- 2 task
$s = New-Slide $L_TXT_PIC @"
Simen: Input: one smartphone photo with several coins. Output: the total amount.
That means two sub-problems: find every coin (detection) and decide which of the 8 coins it is (classification).
Hard parts: 10, 20 and 50 cent have the same colour; 1, 2 and 5 cent too. Each country has its own head side.
Lighting, background and camera angle change colour and apparent size.
"@
Set-Text (Shape $s 1) @("The task")
Set-Text (Shape $s 4) @(
    "Input: one photo with several Euro coins",
    "Output: the total value",
    "Two sub-problems:",
    "- Detection: where is each coin?",
    "- Classification: which of the 8 coins?",
    "Why it is hard:",
    "- same colour: 1/2/5c and 10/20/50c",
    "- 20+ national designs on the head side",
    "- light, background, viewing angle") 14
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 2) @("$([char]0x00A9) own photo")
$null = Add-Pic $s "task.jpg" 383 44 295 340

# ---------------------------------------------------------------- 3 three approaches
$s = New-Slide $L_TEXT @"
Simen: We built three complete pipelines with the same output format (class + box + confidence per coin),
so one evaluation script can compare all of them and we can also combine parts, e.g. classical detection + CNN.
A is fully classical, B splits the work between a detector and a classifier, C lets one YOLO model do both.
"@
Set-Text (Shape $s 1) @("Three ways to the total")
Remove-Shape $s "Content Placeholder*"
$rowsDef = @(
    @("A", "Hough circles", "Colour + size features", "classical"),
    @("B", "YOLO (1 class: coin)", "CNN (ResNet-18)", "deep learning"),
    @("C", "YOLO (8 classes)", "", "deep learning"))
$y = 100
foreach ($r in $rowsDef) {
    $null = Add-Box $s $r[0] 42 $y 44 44 $ORANGE $WHITE 20 $true 9
    if ($r[2]) {
        $null = Add-Box $s $r[1] 104 $y 190 44 $BLUE $WHITE 13
        Add-Arrow $s 300 ($y + 14) 22 16
        $null = Add-Box $s $r[2] 328 $y 190 44 $BLUE $WHITE 13
    } else {
        $null = Add-Box $s "$($r[1])  $DASH  detection + class in one step" 104 $y 414 44 $BLUE $WHITE 13
    }
    Add-Arrow $s 524 ($y + 14) 22 16
    $null = Add-Box $s "Sum" 552 $y 60 44 $LIGHT $BLUE 13
    $null = Add-Label $s $r[3] 620 ($y + 14) 70 20 10 $GREY
    $y += 66
}
$null = Add-Label $s "Same output for all: class + box + confidence per coin  $ARR  one shared evaluation, parts can be combined (e.g. classical detection + CNN)" 42 300 636 40 13 $BLUE $true

# ---------------------------------------------------------------- 4 section part 1
$s = New-Slide $L_SECTION "Simen continues with the deep learning part."
Set-Text (Shape $s 1) @("Part 1 $DOT Simen Cherubin")
Set-Text (Shape $s 2) @("Deep learning: YOLO + CNN")

# ---------------------------------------------------------------- 5 YOLO detector
$s = New-Slide $L_BUL_PIC @"
Simen: YOLO11n is the smallest current YOLO model, trained with a single class 'coin' (single_cls).
Training data: the Kaggle Euro coins dataset (dataset2), 120 training and 30 validation photos.
We trained on a laptop CPU: 640 px input, batch 8, horizontal and vertical flips (a coin outline is symmetric),
no free rotation because rotating a box makes it larger than the coin.
On validation the detector is practically perfect. On our own test set it still finds every coin (recall 1.00),
but it also fires on the quilted leather background - more about that in the results.
"@
Set-Text (Shape $s 1) @("YOLO coin detector")
Set-Text (Shape $s 2) @(
    "YOLO11n, one class: coin",
    "Kaggle dataset: 120 train / 30 val photos",
    "640 px, batch 8, CPU, early stopping",
    "Flips allowed: a coin outline is symmetric",
    "Validation:",
    "- precision 0.999, recall 1.000",
    "- mAP50-95 0.993",
    "Own test set: recall 1.00, precision 0.91") 14
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 3) @("$([char]0x00A9) own photo")
$null = Add-Pic $s "yolo.jpg" 383 44 295 340

# ---------------------------------------------------------------- 6 YOLO 8 classes
$s = New-Slide $L_TEXT @"
Simen: Variant C: the same YOLO, but with the 8 coin classes.
Problem: the standard augmentations break the classes. A mirrored coin has mirrored digits, which never appears in a photo.
Free rotation enlarges the boxes (on average 26 %, at 45 degrees 41 %). So we wrote our own trainer that rotates
each batch by 0, 90, 180 or 270 degrees and rotates the boxes with it.
It trained for 93 epochs and looked good on validation (94.5 % correct classes), but on our test set it dropped to 45 %.
"@
Set-Text (Shape $s 1) @("YOLO with 8 classes (variant C)")
$c = Shape $s 2
$c.Height = 150
Set-Text $c @(
    "Same YOLO11n, but the 8 coin classes as output",
    "No flips: mirrored digits never occur in real photos",
    "No free rotation: boxes grow by 26 % on average",
    "Own trainer: rotates each batch by 0/90/180/270$DEG, boxes rotated along",
    "93 epochs: val mAP50 0.985, 94.5 % correct classes  $ARR  test set: 45 %") 14
Bold-Prefix $c 5 9
$null = Add-Pic $s "rot90.jpg" 42 250 636 135

# ---------------------------------------------------------------- 7 CNN
$s = New-Slide $L_BUL_PIC @"
Simen: For variant B the detector only says 'coin'; a CNN decides the class from a square crop around each box.
We use a ResNet-18 pre-trained on ImageNet (transfer learning); a small CNN trained from scratch was clearly worse.
Training data: about 11,000 coin crops from three public datasets. Augmentation: any rotation, small shifts,
colour jitter - again no flipping. The first 5 epochs only train the new output layer.
The confusion matrix is on the Roboflow test split: 89 % accuracy; mistakes stay inside a colour group.
"@
Set-Text (Shape $s 1) @("CNN classifier (variant B)")
Set-Text (Shape $s 2) @(
    "Input: square crop around each YOLO box (160 px)",
    "ResNet-18, pre-trained on ImageNet",
    "- beat a small CNN trained from scratch",
    "~11,000 crops from 3 public datasets",
    "Augmentation: rotation 0-360$DEG, shift, colour jitter, no flips",
    "First 5 epochs: only the new output layer",
    "Public test split: 89 % accuracy",
    "Own test set: 79 % (tails 92 %, heads 70 %)") 14
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 3) @("Confusion matrix, euro_small test")
$p = $s.Shapes.AddPicture((Join-Path $Root "results\cnn\e5_resnet_all3\confusion_euro_small_test.png"), 0, -1, 383, 44)
$p.LockAspectRatio = -1; $r = [Math]::Min(295 / $p.Width, 340 / $p.Height); $p.Width = $p.Width * $r
$p.Left = 383 + (295 - $p.Width) / 2; $p.Top = 44 + (340 - $p.Height) / 2

# ---------------------------------------------------------------- 8 section part 2
$s = New-Slide $L_SECTION "Thomas takes over: the classical pipeline (variant A)."
Set-Text (Shape $s 1) @("Part 2 $DOT Thomas Kleemayr")
Set-Text (Shape $s 2) @("Classical approach")

# ---------------------------------------------------------------- 9 Hough
$s = New-Slide $L_TEXT @"
Thomas: Detection without any training. The photo is scaled to 960 px, converted to grey, then the Hough transform
(OpenCV HOUGH_GRADIENT_ALT) proposes circles in a wide radius range.
Our first version with a fixed radius range found only 39 % of the coins; a wide range finds them all but also many
false circles. The fix is a score we call edge support: the fraction of the circle that lies on a Canny edge pointing
towards the centre. Weak circles and circles inside another coin are removed (red), the score becomes the confidence.
The Hough + arc-fitting method from Simon's individual assignment is kept as an alternative for partly hidden coins.
"@
Set-Text (Shape $s 1) @("Finding circles without learning")
$c = Shape $s 2
$c.Height = 110
Set-Text $c @(
    "Hough transform (OpenCV HOUGH_GRADIENT_ALT), wide radius range",
    "Edge support = share of the circle lying on a matching Canny edge  $ARR  confidence",
    "Remove weak circles and circles inside another coin",
    "Fixed radius range: 39 % of coins found  $ARR  wide range + filter: 99 % (val)") 14
Bold-Prefix $c 2 12
$null = Add-Pic $s "classic_steps.jpg" 42 205 636 180

# ---------------------------------------------------------------- 10 features
$s = New-Slide $L_TEXT @"
Thomas: Variant A classifies each circle with two hand-made features.
Colour: median a and b in LAB space, separately for the centre (orange) and the outer ring (blue).
This separates copper (1-5 cent), gold (10-50 cent) and bimetal (1 and 2 euro, centre and ring differ).
Size: diameters only work relative to each other, so we estimate one mm-to-pixel scale per photo for all coins together,
with an extra term for tilted photos. Each class is a Gaussian; colour and size likelihoods are combined.
Weakness: a photo with a single coin has no size reference, so only colour decides.
"@
Set-Text (Shape $s 1) @("Classifying by colour and size (variant A)")
Remove-Shape $s "Content Placeholder*"
$null = Add-Label $s "Colour" 42 92 300 20 16 $BLUE $true
$null = Add-Label $s "Median a/b (LAB) of centre and outer ring`rcopper / gold / bimetal" 42 114 300 44 13 (Rgb 30 30 30)
$null = Add-Label $s "Size" 380 92 300 20 16 $BLUE $true
$null = Add-Label $s "One mm $ARR px scale per photo for all coins`r+ correction for tilted photos" 380 114 300 44 13 (Rgb 30 30 30)
$null = Add-Pic $s "features.jpg" 42 170 636 175
$null = Add-Label $s "Validation: 75 % correct classes $DOT single coin: only colour left (known weakness)" 42 352 636 22 13 $BLUE $true

# ---------------------------------------------------------------- 11 preprocessing
$s = New-Slide $L_TEXT @"
Thomas: We expected white balance and contrast enhancement (CLAHE) to help with different lighting.
We measured it twice. First the colour separation of copper vs gold coins on all 150 Kaggle photos:
gray-world white balance makes it clearly worse, because it pulls the coin colours towards grey. CLAHE changes nothing.
Second the complete pipelines on validation: A and C get worse, B is unaffected.
So the final pipeline uses the raw photo. A negative result, but a measured one.
"@
Set-Text (Shape $s 1) @("Did preprocessing help?  No.")
Remove-Shape $s "Content Placeholder*"
$null = Add-Label $s "Colour separation copper vs gold (150 photos, higher = better)" 42 92 300 34 13 $BLUE $true
$T = Add-Table $s @(
    @("Preprocessing", "Separation"),
    @("none", "1.35"),
    @("CLAHE", "1.35"),
    @("white balance", "0.84"),
    @("WB + CLAHE", "0.85")) 42 130 290 120 13 @(170, 120)
Highlight $T 2 2
$null = Add-Label $s "Exact total per photo (validation, 30 photos)" 380 92 300 34 13 $BLUE $true
$T = Add-Table $s @(
    @("", "none", "CLAHE", "WB + CLAHE"),
    @("A", "60 %", "50 %", "30 %"),
    @("B", "97 %", "97 %", "97 %"),
    @("C", "83 %", "47 %", "50 %")) 380 130 298 100 13 @(58, 72, 72, 96)
Highlight $T 2 2; Highlight $T 4 2
$null = Add-Label $s "White balance pulls the coin colours towards grey  $ARR  final pipeline uses the raw photo" 42 275 636 40 14 (Rgb 30 30 30) $true

# ---------------------------------------------------------------- 12 section part 3
$s = New-Slide $L_SECTION "Simon: the tools we wrote, the test set and the results."
Set-Text (Shape $s 1) @("Part 3 $DOT Simon Franz")
Set-Text (Shape $s 2) @("Tools & results")

# ---------------------------------------------------------------- 13 scripts & workflow
$s = New-Slide $L_TEXT @"
Simon: Every step is a script in the repository, so every number in this talk can be reproduced.
1 Data: prepare_dataset2 makes one fixed 80/20 split by photo, so YOLO and the CNN train on the same images and no val coin
leaks into training; the crop scripts cut square coin crops, also from the Roboflow euro_small set (labels mapped by name).
2 Train: YOLO with 1 or 8 classes (own 90-degree rotation, no flips), the ResNet-18 (head first, then layer 3 and 4),
and the colour Gaussians of the classical classifier.
3 Run: count_coins turns a photo into a total with variant A, B or C, or any mix such as classical detection + CNN.
Weights come from a GitHub release.
4 Evaluate: evaluate.py runs every system on the same labelled photos, matches boxes at IoU 0.5 and reports
detection, class and amount separately. eval_cnn tests the CNN alone on ground-truth boxes, eval_color tested preprocessing.
Bottom row: the test set. Boxes are proposed by YOLO and Hough, but every class is set by a human, and it was evaluated once.
All scripts share one library and one box format, so all systems are compared with identical code.
"@
Set-Text (Shape $s 1) @("Scripts & workflow")
Remove-Shape $s "Content Placeholder*"

function Add-Script($s, $name, $kw, $l, $t, $w, $h, $fill = $LIGHT, $color = $BLUE) {
    $b = Add-Box $s "$name`r$kw" $l $t $w $h $fill $color 10 $false
    $b.TextFrame.MarginTop = 2; $b.TextFrame.MarginBottom = 2
    $tr = $b.TextFrame.TextRange
    $p1 = $tr.Paragraphs(1); $p1.Font.Bold = -1; $p1.Font.Size = 11
    if ($name -notlike "* *") { $p1.Font.Name = "Consolas" }
    if ($fill -eq $LIGHT) { $tr.Paragraphs(2).Font.Color.RGB = $GREY }
    return $b
}
$UNION = [char]0x222A
$cols = @(
    @("1  Data", @(
        @("prepare_dataset2", "split by photo, crops"),
        @("prepare_*_crops", "euro_small, preprocessed"),
        @("~11k coin crops", "dataset2 $DOT kaa $DOT euro_small"))),
    @("2  Train", @(
        @("train_yolo_detect", "1 / 8 classes, rot90, no flip"),
        @("train_cnn", "ResNet-18 fine-tuning"),
        @("fit_features", "LAB colour Gaussians (A)"))),
    @("3  Run", @(
        @("count_coins", "photo $ARR total in $EUR"),
        @("detect_classic", "Hough + edge support"),
        @("download_weights", "fetch trained weights"))),
    @("4  Evaluate", @(
        @("evaluate", "all systems, IoU $GE 0.5"),
        @("eval_cnn", "CNN alone on GT boxes"),
        @("eval_color", "preprocessing ablation"))))
$x = 42; $cw = 140; $gap = 25
for ($i = 0; $i -lt 4; $i++) {
    $null = Add-Box $s $cols[$i][0] $x 95 $cw 26 $BLUE $WHITE 13
    if ($i -lt 3) { Add-Arrow $s ($x + $cw + 5) 100 ($gap - 10) 16 }
    $y = 127
    foreach ($it in $cols[$i][1]) {
        if ($it[0] -like "~*") {
            $b = Add-Script $s $it[0] $it[1] $x $y $cw 44 $WHITE $BLUE
            $b.Line.Visible = -1; $b.Line.ForeColor.RGB = $BLUE; $b.Line.Weight = 1
        } else { $null = Add-Script $s $it[0] $it[1] $x $y $cw 44 }
        $y += 49
    }
    $x += $cw + $gap
}
# test-set track
$row = @(
    @("Test set", "", 80, $ORANGE, $WHITE),
    @("propose_boxes", "YOLO $UNION Hough boxes", 130, $LIGHT, $BLUE),
    @("label_tool", "classes set by hand", 130, $LIGHT, $BLUE),
    @("67 photos", "527 coins", 105, $BLUE, $WHITE),
    @("evaluate", "once, at the end", 111, $LIGHT, $BLUE))
$x = 42
for ($i = 0; $i -lt $row.Count; $i++) {
    $it = $row[$i]
    if ($it[1]) { $null = Add-Script $s $it[0] $it[1] $x 282 $it[2] 40 $it[3] $it[4] }
    else { $null = Add-Box $s $it[0] $x 282 $it[2] 40 $it[3] $it[4] 13 }
    if ($i -lt $row.Count - 1) { Add-Arrow $s ($x + $it[2] + 3) 294 14 16 }
    $x += $it[2] + 20
}
$null = Add-Label $s "One library, one box format  $ARR  every system evaluated with the same code on the same photos" 42 334 636 24 13 $BLUE $true 2

# ---------------------------------------------------------------- 14 labelling
$s = New-Slide $L_BUL_PIC @"
Simon: The validation set had also been used to choose models, so we needed an independent test set.
We took 67 photos ourselves. To label 527 coins quickly, propose_boxes.py suggests boxes from YOLO at a very low
threshold plus the classical detector. In label_tool.py every class is assigned by hand with keys 1 to 8,
wrong boxes are deleted, missing ones drawn. The tool also records the photo conditions and shows the label sum
as a cross-check against the real coins. The test set was evaluated exactly once, at the very end.
"@
Set-Text (Shape $s 1) @("Labelling the test set")
Set-Text (Shape $s 2) @(
    "Validation was used for model choice  $ARR  need an independent test set",
    "Boxes proposed by YOLO + classical detector",
    "Every class set by hand (keys 1-8)",
    "Per photo: background, flash, angle, side, foreign coins",
    "Label sum as cross-check",
    "Evaluated once, at the end, nothing tuned on it") 14
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 3) @("label_tool.py")
$null = Add-Pic $s "label_tool.jpg" 383 44 295 340

# ---------------------------------------------------------------- 15 test set
$s = New-Slide $L_PIC @"
Simon: 67 photos, 527 coins. Five backgrounds, with and without flash, top-down and angled,
heads-only and tails-only photos with the same coins, each class once alone, some overlapping coins,
and in 12 photos foreign coins as a stress test - they are not labelled, so counting them is an error.
"@
Set-Text (Shape $s 1) @("Test set: 67 photos, 527 coins")
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 2) @("$([char]0x00A9) own photos")
$null = Add-Pic $s "testset.jpg" 43 89 635 250
$null = Add-Label $s "5 backgrounds $DOT 19 flash $DOT 20 angled $DOT heads / tails $DOT 14 single $DOT overlaps $DOT 12 with foreign coins" 43 350 635 22 13 $BLUE $true 2

# ---------------------------------------------------------------- 16 results table
$s = New-Slide $L_TEXT @"
Simon: The main result. Detection is not the problem: both YOLO variants find practically every coin.
The bottleneck is classification. Best are B and classical detection + CNN: about one photo in three is counted exactly.
Twelve photos contain foreign coins. No system can reject them, so these twelve are wrong for every system.
Without them, B reaches 44 % and classical + CNN 42 % exact totals; the ranking stays the same.
A has the smallest mean error: it is rarely exact, but rarely far off.
The near-zero bias of classical + CNN is cancellation: foreign coins add money, coins missed by Hough remove money.
Without foreign coins it under-counts by 25 cent, like A. B over-counts by 65 cent, mostly false coins on leather.
C collapses: 45 % correct classes.
"@
Set-Text (Shape $s 1) @("Results on the test set")
Remove-Shape $s "Content Placeholder*"
$T = Add-Table $s @(
    @("Variant", "Precision", "Recall", "Correct class", "Exact total", "Mean error", "Bias"),
    @("A  classical", "0.95", "0.86", "67 %", "13 %", "53 ct", "-11 ct"),
    @("B  YOLO + CNN", "0.91", "1.00", "79 %", "36 %", "76 ct", "+65 ct"),
    @("C  YOLO 8 classes", "0.94", "0.99", "45 %", "9 %", "75 ct", "+34 ct"),
    @("classical + CNN", "0.95", "0.86", "82 %", "34 %", "64 ct", "+3 ct")) 42 95 636 130 13 @(150, 76, 66, 92, 86, 90, 76)
Highlight $T 3 3; Highlight $T 3 5; Highlight $T 5 4; Highlight $T 2 6
$null = Add-Label $s "All 67 photos. Without the 12 photos with foreign coins: B 44 %, classical + CNN 42 %, A 16 %, C 11 % exact.`rPhotos with foreign coins: 0 % exact for every system (no class for `"not a Euro coin`")." 42 218 636 36 12 $GREY $false 1
$null = Add-Box $s "Detection is solved`rYOLO recall 0.99-1.00" 42 272 196 70 $LIGHT $BLUE 14
$null = Add-Box $s "Classification is the bottleneck`r45-82 % correct" 262 272 196 70 $LIGHT $BLUE 14
$null = Add-Box $s "Best total: ~1 in 3 photos exact`rB and classical + CNN" 482 272 196 70 $LIGHT $BLUE 14

# ---------------------------------------------------------------- 17 val vs test chart
$s = New-Slide $L_TEXT @"
Simon: Compared with validation, every variant drops sharply. B went from 29 of 30 photos to about one in three.
Validation photos come from the same dataset as the training photos: same coins, same backgrounds, same camera.
Our own photos have new backgrounds, new national designs and foreign coins. C is hit hardest: it learned the dataset,
not the coins. This is why the independent test set matters.
"@
Set-Text (Shape $s 1) @("Validation was far too optimistic")
Remove-Shape $s "Content Placeholder*"
$data = @(@("A", 0.60, 0.134), @("B", 0.967, 0.358), @("C", 0.833, 0.090), @("classical + CNN", 0.967, 0.343))
$chartOk = $false
try {
    $cs = $s.Shapes.AddChart2(201, 51, 42, 92, 430, 290, $true)   # xlColumnClustered
    $ch = $cs.Chart
    $cd = $ch.ChartData; $cd.Activate()
    $wb = $null; for ($k = 0; $k -lt 40 -and -not $wb; $k++) { Start-Sleep -Milliseconds 250; $wb = $cd.Workbook }
    $ws = $wb.Worksheets.Item(1)
    $ws.Range("A1:D10").ClearContents()
    $ws.Range("B1").Value2 = "Validation (30 photos)"; $ws.Range("C1").Value2 = "Own test set (67 photos)"
    for ($i = 0; $i -lt 4; $i++) {
        $row = $i + 2
        $ws.Range("A" + $row).Value2 = [string]$data[$i][0]
        $ws.Range("B" + $row).Value2 = [double]$data[$i][1]
        $ws.Range("C" + $row).Value2 = [double]$data[$i][2]
    }
    $ch.SetSourceData("='" + $ws.Name + "'!`$A`$1:`$C`$5")
    $wb.Application.WindowState = -4140; $wb.Close()
    $ch.HasTitle = -1; $ch.ChartTitle.Text = "Photos with the exact total"
    $ch.ChartTitle.Format.TextFrame2.TextRange.Font.Size = 14
    $ch.HasLegend = -1; $ch.Legend.Position = -4107   # bottom
    $ch.SeriesCollection(1).Format.Fill.ForeColor.RGB = Rgb 150 175 200
    $ch.SeriesCollection(2).Format.Fill.ForeColor.RGB = $ORANGE
    foreach ($k in 1, 2) { $sc = $ch.SeriesCollection($k); $sc.HasDataLabels = -1; $sc.DataLabels().NumberFormat = "0%"; $sc.DataLabels().Format.TextFrame2.TextRange.Font.Size = 11 }
    $ax = $ch.Axes(2); $ax.MinimumScale = 0; $ax.MaximumScale = 1; $ax.TickLabels.NumberFormat = "0%"; $ax.HasMajorGridlines = 0
    $ch.ChartGroups(1).GapWidth = 80
    $chartOk = $true
} catch { Write-Warning "chart failed (line $($_.InvocationInfo.ScriptLineNumber)): $_" }
$null = Add-Label $s "Why?" 500 100 178 22 16 $BLUE $true
$null = Add-Label $s "Val photos come from the training dataset: same coins, backgrounds, camera`r`rOwn photos: new backgrounds, national sides, foreign coins`r`rC learned the dataset, not the coins" 500 128 178 240 13 (Rgb 30 30 30)

# ---------------------------------------------------------------- 18 failure cases
$s = New-Slide $L_TXT_PIC @"
Simon: Where it breaks. The detector marks the diamond pattern of quilted leather as coins, up to 0.84 confidence:
34 of B's 55 false detections come from three leather photos (here: 037). The classical detector loses a third of the coins on
angled photos, because coins become ellipses. The CNN knows the tails sides much better than the many national head sides.
And no variant can reject foreign coins - every one of them is counted as some Euro coin.
"@
Set-Text (Shape $s 1) @("Where it breaks")
$c = Shape $s 4
Set-Text $c @(
    "Leather pattern = coin: 34 of B's 55 false detections",
    "Angled photos: classical recall 0.97 $ARR 0.67",
    "Head side: CNN 70 % vs tails 92 %",
    "Foreign coins: 0 of 12 photos exact, always counted as Euro",
    "Single coin: CNN 14/14, colour/size only 4/14") 14
foreach ($pair in @(@(1, 15), @(2, 14), @(3, 10), @(4, 14), @(5, 12))) { Bold-Prefix $c $pair[0] $pair[1] }
Remove-Shape $s "Picture Placeholder*"
Set-Text (Shape $s 2) @("red = false detection, $([char]0x00A9) own photo")
$null = Add-Pic $s "leather_fp.jpg" 383 44 295 340

# ---------------------------------------------------------------- 19 conclusions
$s = New-Slide $L_2COL @"
Simon: Summary: detection is solved by YOLO; classification decides the result.
The best combination is a detector plus a separate CNN, and a classical detector is a competitive choice for top-down photos.
Validation numbers were misleading; an own, independent test set showed the real performance.
Next steps follow directly from the failure cases.
"@
Set-Text (Shape $s 1) @("Conclusions & next steps")
Set-Text (Shape $s 2) @(
    "What we learned",
    "Detection is solved by YOLO, classification decides",
    "Detector + separate CNN beats one 8-class YOLO",
    "Classical detection is competitive for top-down photos",
    "Preprocessing did not help",
    "Validation was misleading: own test set was essential") 14
Set-Text (Shape $s 3) @(
    "Next steps",
    "More head sides in the CNN training data",
    "Hard negatives: textured backgrounds",
    "Coin size as extra input for the CNN",
    "Reject class for foreign coins",
    "Ellipse fitting for angled photos") 14
foreach ($k in 2, 3) { $p1 = (Shape $s $k).TextFrame.TextRange.Paragraphs(1); $p1.Font.Bold = -1; $p1.Font.Color.RGB = $BLUE; $p1.ParagraphFormat.Bullet.Visible = 0 }

# ---------------------------------------------------------------- 20 closing
$s = New-Slide $L_CLOSE "All three. Questions."
Set-Text (Shape $s 1) @("Thank you $DASH questions?")
Set-Text (Shape $s 2) @("github.com/gmongit/coincounter")

# remove the template's guideline slide and save
$pres.Slides(1).Delete()
if (Test-Path $Out) { Remove-Item $Out }
$pres.SaveAs($Out)
"saved $Out  slides: $($pres.Slides.Count)  chart: $chartOk"
$pres.Close()
if ($app.Presentations.Count -eq 0) { $app.Quit() }   # never close presentations the user has open
