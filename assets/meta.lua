-- Use a page's subtitle as its description for search engines
function Meta(m)
  if not m["description-meta"] and m.subtitle then
    m["description-meta"] = pandoc.utils.stringify(m.subtitle)
  end
  return m
end
